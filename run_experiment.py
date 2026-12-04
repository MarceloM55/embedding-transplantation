#!/usr/bin/env python3
"""Reproduce the four-method cross-tokenizer transfer experiments.

The computational pipeline intentionally preserves the original notebook's
sequential execution order because multiple experiment stages share model,
embedding, calibration, and evaluation state.
"""
from __future__ import annotations

import argparse
import json as _cli_json
import os as _cli_os
from pathlib import Path as _Path


def _parse_cli():
    parser = argparse.ArgumentParser(
        description="Run the Qwen2.5 → GPT-2 four-method cross-tokenizer experiments."
    )
    parser.add_argument(
        "--scale", default="5", choices=["0", "1", "2", "3", "4", "5", "auto"],
        help="Model scale φ (0–5) or 'auto' to estimate the largest scale for this GPU. Default: 5."
    )
    parser.add_argument(
        "--overrides", default="{}",
        help='JSON object overriding scale-config fields, e.g. \'{"n_seeds": 2, "n_targets": 4}\'.'
    )
    parser.add_argument(
        "--output-dir", default="results_4modelos",
        help="Directory for CSV/JSON results and generated figures. Default: results_4modelos/"
    )
    args = parser.parse_args()
    try:
        overrides = _cli_json.loads(args.overrides)
    except json.JSONDecodeError as exc:
        parser.error(f"--overrides must be valid JSON: {exc}")
    if not isinstance(overrides, dict):
        parser.error("--overrides must decode to a JSON object")
    output_dir = _Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    return args, overrides, output_dir, figure_dir


CLI_ARGS, CLI_OVERRIDES, OUTPUT_DIR, FIGURE_DIR = _parse_cli()
MODEL_SCALE = "auto" if CLI_ARGS.scale == "auto" else int(CLI_ARGS.scale)
OVERRIDES = CLI_OVERRIDES

# Headless plotting: plt.show() saves the current figure instead of opening a GUI.
_cli_os.environ.setdefault("MPLBACKEND", "Agg")



# ============================================================================
# SECTION: 0. Ambiente
# Source notebook cell: 3
# ============================================================================

# [Modelos: random, combined, param_wip, proc_focus_wip | Função: Inicializa dependências, semente/device CUDA e precisão numérica base para Qwen2.5 e GPT-2]
import os, gc, math, random, time, itertools, json, warnings
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import rankdata
import matplotlib.pyplot as plt


# Display pandas tables in a useful form when the script is run outside Jupyter.
try:
    from IPython.display import display
except ImportError:  # pragma: no cover - IPython is listed in requirements.txt
    def display(value):
        print(value)


def _save_current_figure(*_args, **_kwargs):
    """Save the active Matplotlib figure; used as the CLI equivalent of plt.show()."""
    import matplotlib.pyplot as _plt
    if _plt.get_fignums():
        existing = sorted(FIGURE_DIR.glob("figure_*.png"))
        figure_number = len(existing) + 1
        destination = FIGURE_DIR / f"figure_{figure_number:02d}.png"
        _plt.savefig(destination, dpi=180, bbox_inches="tight")
        print(f"Figure saved: {destination}")
        _plt.close("all")


plt.show = _save_current_figure
from transformers import AutoTokenizer, AutoModelForCausalLM

warnings.filterwarnings("ignore")
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEVICE.type == "cuda":
    major, _ = torch.cuda.get_device_capability(0)
    # T4 (sm_75) não tem bf16 nativo; is_bf16_supported() pode devolver True por emulação lenta.
    DTYPE = torch.bfloat16 if major >= 8 else torch.float16
    GPU_NAME = torch.cuda.get_device_name(0)
    GPU_GB = torch.cuda.get_device_properties(0).total_memory / 1e9
else:
    DTYPE, GPU_NAME, GPU_GB = torch.float32, "CPU", 0.0
print(f"Device: {GPU_NAME} | VRAM: {GPU_GB:.1f} GB | dtype: {DTYPE} | torch {torch.__version__}")


# ============================================================================
# SECTION: 1. Variável de escala de modelagem (φ)
# Source notebook cell: 5
# ============================================================================

# [Modelos: random, combined, param_wip, proc_focus_wip | Função: Define o escalonamento de hardware (φ), pares Qwen2.5/GPT-2, nº de alvos, âncoras, templates, seeds e épocas para todos os modelos]
MODEL_SCALE = "auto" if CLI_ARGS.scale == "auto" else int(CLI_ARGS.scale)  # supplied by CLI
OVERRIDES = CLI_OVERRIDES  # supplied by CLI

# (professor, receptor, params professor [B], params receptor [B])
LADDER = [
    ("Qwen/Qwen2.5-0.5B", "openai-community/gpt2",        0.494, 0.124),  # φ0  CPU / teste rápido
    ("Qwen/Qwen2.5-0.5B", "openai-community/gpt2-medium", 0.494, 0.355),  # φ1
    ("Qwen/Qwen2.5-1.5B", "openai-community/gpt2-medium", 1.54,  0.355),  # φ2
    ("Qwen/Qwen2.5-3B",   "openai-community/gpt2-large",  3.09,  0.774),  # φ3  teto da T4
    ("Qwen/Qwen2.5-7B",   "openai-community/gpt2-xl",     7.62,  1.558),  # φ4  A100 40 GB
    ("Qwen/Qwen2.5-14B",  "openai-community/gpt2-xl",     14.77, 1.558),  # φ5  A100 80 GB (40 GB apertado)
]
BASE   = dict(n_targets=8, n_anchors=860, n_train_templates=4, n_seeds=3, epochs=120)
GROWTH = dict(n_targets=1.35, n_anchors=1.01, n_train_templates=1.12, n_seeds=1.25)
EPOCH_STEP = 20
OVERHEAD_GB = 2.0          # contexto CUDA + ativações + logits dos testes funcionais
VRAM_HEADROOM = 0.80       # só usa até 80% da VRAM total

@dataclass
class ScaleConfig:
    phi: int
    teacher_id: str
    student_id: str
    n_targets: int
    n_anchors: int
    n_train_templates: int
    n_seeds: int
    epochs: int
    est_vram_gb: float

def est_vram_gb(phi):
    _, _, pt, ps = LADDER[phi]
    bytes_per_param = 2 if DTYPE != torch.float32 else 4
    return bytes_per_param * (pt + ps) + OVERHEAD_GB

def make_config(phi):
    t_id, s_id, _, _ = LADDER[phi]
    v = {k: int(round(BASE[k] * GROWTH[k] ** phi)) for k in GROWTH}
    v["epochs"] = BASE["epochs"] + EPOCH_STEP * phi
    cfg = ScaleConfig(phi, t_id, s_id, est_vram_gb=round(est_vram_gb(phi), 1), **v)
    for k, val in OVERRIDES.items():
        setattr(cfg, k, val)
    return cfg

def pick_phi():
    if DEVICE.type != "cuda":
        return 0
    best = 0
    for p in range(len(LADDER)):
        if est_vram_gb(p) <= VRAM_HEADROOM * GPU_GB:
            best = p
    return best

PHI = pick_phi() if MODEL_SCALE == "auto" else int(MODEL_SCALE)
assert 0 <= PHI < len(LADDER), f"MODEL_SCALE deve estar em 0..{len(LADDER)-1}"
cfg = make_config(PHI)

ladder_df = pd.DataFrame([asdict(make_config(p)) for p in range(len(LADDER))])
for name, gb in [("T4", 15.8), ("A100-40", 42.5), ("A100-80", 85.0)]:
    ladder_df[f"cabe_{name}"] = ladder_df.est_vram_gb <= VRAM_HEADROOM * gb
display(ladder_df)
print(f"\n>>> φ escolhido = {PHI}  |  {cfg}")
if cfg.est_vram_gb > VRAM_HEADROOM * max(GPU_GB, 1e-9) and DEVICE.type == "cuda":
    print(f"AVISO: estimativa {cfg.est_vram_gb} GB > {VRAM_HEADROOM:.0%} de {GPU_GB:.1f} GB. Reduza MODEL_SCALE.")


# ============================================================================
# SECTION: 2. Configuração experimental — `combined` Restrito vs. `param_wip` vs. `proc_focus_wip`
# Source notebook cell: 7
# ============================================================================

# [Modelos: random, combined, param_wip, proc_focus_wip | Função: Define os alvos científicos, âncoras (para benchmark GOLD e treino restrito), moldes contextuais do Qwen2.5 e prompts funcionais do GPT-2]
# (palavra, domínios, gloss) — alvos avaliados nos experimentos
TARGET_POOL = [
    ("photosynthesis", {"bio","chem"}, "is the process by which plants use sunlight to turn water and carbon dioxide into sugar and oxygen"),
    ("bioluminescence", {"bio"}, "is the emission of light by living organisms such as fireflies and deep-sea fish"),
    ("thermodynamics", {"phys"}, "is the branch of physics that studies heat, energy, and work"),
    ("electroencephalography", {"neuro","med"}, "is a method of recording the electrical activity of the brain using electrodes on the scalp"),
    ("quasar", {"astro"}, "is an extremely bright and distant galactic nucleus powered by a supermassive black hole"),
    ("mitochondrion", {"bio"}, "is the organelle in a cell that produces most of its chemical energy"),
    ("photosensitive", {"phys","bio"}, "describes a material or organ that reacts to light"),
    ("geothermal", {"earth","phys"}, "describes energy or heat that comes from inside the Earth"),
    ("spectroscopy", {"phys","chem","astro"}, "is the study of how matter interacts with light across different wavelengths"),
    ("chromatography", {"chem"}, "is a laboratory technique for separating the components of a mixture"),
    ("neurotransmitter", {"neuro","bio","med"}, "is a chemical messenger that carries signals between nerve cells"),
    ("photovoltaic", {"phys"}, "describes devices that convert sunlight directly into electricity"),
    ("seismology", {"earth","phys"}, "is the scientific study of earthquakes and the waves they send through the Earth"),
    ("supernova", {"astro","phys"}, "is the explosion of a massive star at the end of its life"),
    ("exoplanet", {"astro"}, "is a planet that orbits a star outside our solar system"),
    ("chlorophyll", {"bio","chem"}, "is the green pigment in plants that absorbs light for photosynthesis"),
    ("endothermic", {"chem","phys"}, "describes a reaction that absorbs heat from its surroundings"),
    ("electrolysis", {"chem","phys"}, "is a process that uses electric current to drive a chemical reaction such as splitting water"),
    ("neuroplasticity", {"neuro","bio"}, "is the ability of the brain to reorganize itself by forming new connections"),
    ("tectonics", {"earth"}, "is the study of the large-scale movement of the plates of the Earth's crust"),
    ("magnetosphere", {"astro","earth","phys"}, "is the region around a planet dominated by its magnetic field"),
    ("nucleotide", {"bio","chem"}, "is the basic building block of DNA and RNA"),
    ("hemoglobin", {"bio","med","chem"}, "is the protein in red blood cells that carries oxygen"),
    ("superconductivity", {"phys"}, "is a state in which a material conducts electricity with zero resistance"),
    ("interferometer", {"phys","astro"}, "is an instrument that combines waves to measure tiny differences in distance"),
    ("volcanology", {"earth"}, "is the scientific study of volcanoes and their eruptions"),
    ("ribosome", {"bio"}, "is the cellular machine that builds proteins from instructions in RNA"),
    ("pulsar", {"astro","phys"}, "is a rapidly rotating neutron star that emits regular pulses of radiation"),
    ("electromagnetism", {"phys"}, "is the force between electrically charged particles and magnetic fields"),
    ("immunology", {"med","bio"}, "is the study of how the body defends itself against disease"),
    ("hydrothermal", {"earth","chem"}, "describes processes involving hot water circulating beneath the Earth's surface"),
    ("astrophysics", {"astro","phys"}, "is the branch of astronomy that applies physics to stars, galaxies, and the universe"),
    ("oscilloscope", {"phys"}, "is an instrument that displays electrical signals as waves on a screen"),
    ("phytoplankton", {"bio","earth"}, "is the community of tiny drifting plants that feed ocean life and produce oxygen"),
    ("radioactivity", {"phys","chem"}, "is the spontaneous emission of radiation from unstable atomic nuclei"),
    ("cardiovascular", {"med","bio"}, "describes the heart and blood vessels that circulate blood through the body"),
    # reservas: entram se algum acima já for token único no receptor
    ("catalysis", {"chem"}, "is the speeding up of a chemical reaction by a substance that is not consumed"),
    ("biodiversity", {"bio","earth"}, "is the variety of living species found in a habitat or on the whole planet"),
    ("antibacterial", {"med","bio","chem"}, "describes a substance that kills bacteria or stops them from growing"),
    ("seismograph", {"earth","phys"}, "is an instrument that records the vibrations of the ground during earthquakes"),
    ("radiotelescope", {"astro","phys"}, "is an instrument that collects radio waves from distant objects in space"),
]

# (palavra, domínios) — 215 âncoras científicas anotadas por domínio
ANCHOR_POOL = [
    ("plant",{"bio"}),("light",{"phys"}),("energy",{"phys"}),("chemical",{"chem"}),("biology",{"bio"}),("organism",{"bio"}),
    ("cell",{"bio"}),("heat",{"phys"}),("temperature",{"phys","earth"}),("physics",{"phys"}),("electricity",{"phys"}),
    ("brain",{"neuro","med","bio"}),("signal",{"neuro","phys"}),("measurement",{"phys"}),("wave",{"phys"}),
    ("astronomy",{"astro"}),("star",{"astro"}),("galaxy",{"astro"}),("space",{"astro"}),("radiation",{"phys","astro"}),
    ("machine",{"phys"}),("water",{"chem","earth","bio"}),("earth",{"earth","astro"}),("rock",{"earth"}),("volcano",{"earth"}),
    ("reaction",{"chem"}),("molecule",{"chem","bio"}),("oxygen",{"chem","bio"}),("growth",{"bio"}),("process",set()),
    ("instrument",{"phys"}),("medicine",{"med"}),("animal",{"bio"}),("environment",{"earth","bio"}),("power",{"phys"}),("matter",{"phys","chem"}),
    # extras para φ maiores
    ("sun",{"astro","phys"}),("planet",{"astro","earth"}),("telescope",{"astro","phys"}),("atom",{"chem","phys"}),
    ("protein",{"bio","chem"}),("gene",{"bio"}),("enzyme",{"bio","chem"}),("bacteria",{"bio","med"}),("virus",{"bio","med"}),
    ("disease",{"med"}),("blood",{"bio","med"}),("heart",{"med","bio"}),("nerve",{"neuro","bio"}),("neuron",{"neuro","bio"}),
    ("memory",{"neuro"}),("hospital",{"med"}),("drug",{"med","chem"}),("acid",{"chem"}),("metal",{"chem","earth"}),
    ("crystal",{"chem","earth"}),("magnet",{"phys"}),("current",{"phys"}),("voltage",{"phys"}),("laser",{"phys"}),
    ("particle",{"phys"}),("gravity",{"phys","astro"}),("orbit",{"astro","phys"}),("comet",{"astro"}),("moon",{"astro","earth"}),
    ("earthquake",{"earth"}),("mountain",{"earth"}),("ocean",{"earth","bio"}),("climate",{"earth"}),("atmosphere",{"earth","astro"}),
    ("soil",{"earth","bio"}),("mineral",{"earth","chem"}),("fossil",{"earth","bio"}),("tree",{"bio"}),("bird",{"bio"}),
    ("fish",{"bio"}),("forest",{"bio","earth"}),("sugar",{"chem","bio"}),("carbon",{"chem","earth"}),("hydrogen",{"chem","astro"}),
    ("nitrogen",{"chem","bio","earth"}),("calcium",{"chem","bio","med"}),("sodium",{"chem","bio"}),("potassium",{"chem","bio"}),("iron",{"chem","earth","bio"}),
    ("copper",{"chem","phys"}),("silver",{"chem","phys"}),("gold",{"chem","earth"}),("uranium",{"phys","chem","earth"}),("helium",{"chem","astro","phys"}),
    ("electron",{"phys","chem"}),("proton",{"phys","chem"}),("neutron",{"phys","chem"}),("photon",{"phys","astro"}),("quantum",{"phys"}),
    ("velocity",{"phys"}),("acceleration",{"phys"}),("momentum",{"phys"}),("friction",{"phys"}),("pressure",{"phys","earth","chem"}),
    ("density",{"phys","chem"}),("volume",{"phys","chem"}),("mass",{"phys"}),("force",{"phys"}),("frequency",{"phys","neuro"}),
    ("wavelength",{"phys","astro"}),("spectrum",{"phys","astro","chem"}),("lens",{"phys","astro"}),("mirror",{"phys","astro"}),("prism",{"phys"}),
    ("circuit",{"phys"}),("battery",{"chem","phys"}),("resistor",{"phys"}),("capacitor",{"phys"}),("conductor",{"phys"}),
    ("insulator",{"phys"}),("compass",{"phys","earth"}),("radar",{"phys","earth"}),("sonar",{"phys","earth"}),("satellite",{"astro","earth"}),
    ("nebula",{"astro"}),("asteroid",{"astro","earth"}),("meteor",{"astro","earth"}),("cosmos",{"astro"}),("constellation",{"astro"}),
    ("eclipse",{"astro"}),("horizon",{"earth","astro"}),("equator",{"earth"}),("glacier",{"earth"}),("canyon",{"earth"}),
    ("desert",{"earth","bio"}),("island",{"earth","bio"}),("river",{"earth","bio"}),("valley",{"earth"}),("crust",{"earth"}),
    ("mantle",{"earth"}),("magma",{"earth","chem"}),("lava",{"earth"}),("sediment",{"earth"}),("erosion",{"earth"}),
    ("weather",{"earth"}),("storm",{"earth"}),("wind",{"earth","phys"}),("cloud",{"earth"}),("rain",{"earth","bio"}),
    ("tissue",{"bio","med"}),("organ",{"bio","med"}),("muscle",{"bio","med"}),("bone",{"bio","med"}),("skin",{"bio","med"}),
    ("lung",{"bio","med"}),("liver",{"bio","med"}),("kidney",{"bio","med"}),("stomach",{"bio","med"}),("artery",{"med","bio"}),
    ("vein",{"med","bio"}),("immune",{"med","bio"}),("vaccine",{"med","bio"}),("antibiotic",{"med","bio","chem"}),("infection",{"med","bio"}),
    ("therapy",{"med"}),("surgery",{"med"}),("symptom",{"med"}),("diagnosis",{"med"}),("clinic",{"med"}),
    ("cortex",{"neuro","bio","med"}),("synapse",{"neuro","bio"}),("axon",{"neuro","bio"}),("reflex",{"neuro","bio","med"}),("sensory",{"neuro","bio"}),
    ("vision",{"neuro","bio","phys"}),("hearing",{"neuro","bio"}),("sleep",{"neuro","med","bio"}),("emotion",{"neuro"}),("cognition",{"neuro"}),
    ("compound",{"chem"}),("solution",{"chem"}),("solvent",{"chem"}),("catalyst",{"chem","bio"}),("polymer",{"chem"}),
    ("salt",{"chem","earth"}),("gas",{"chem","phys"}),("liquid",{"chem","phys"}),("solid",{"chem","phys"}),("vapor",{"chem","phys","earth"}),
    ("plasma",{"phys","astro","med"}),("fusion",{"phys","astro"}),("fission",{"phys","chem"}),("isotope",{"chem","phys"}),("ion",{"chem","phys","bio"}),
    ("bond",{"chem"}),("oxidation",{"chem"}),("alkali",{"chem"}),("organic",{"chem","bio"}),("lipid",{"bio","chem"}),
    ("amino",{"bio","chem"}),("vitamin",{"bio","med","chem"}),("hormone",{"bio","med","chem"}),("chromosome",{"bio"}),("genome",{"bio"}),
    ("mutation",{"bio"}),("evolution",{"bio"}),("species",{"bio"}),("ecology",{"bio","earth"}),("habitat",{"bio","earth"}),
    ("predator",{"bio"}),("parasite",{"bio","med"}),("fungus",{"bio"}),("algae",{"bio","earth"}),("moss",{"bio"}),
    ("seed",{"bio"}),("root",{"bio"}),("leaf",{"bio"}),("flower",{"bio"}),("pollen",{"bio"}),
]

# Contextos de TREINO da assinatura (palavra no fim; posição extraída = último subtoken da palavra)
TRAIN_TEMPLATE_POOL = [
    "The scientific concept is {word}",
    "Researchers study {word}",
    "An example of this process is {word}",
    "The relevant scientific term is {word}",
    "A textbook chapter about {word}",
    "The professor explained {word}",
    "This article is about {word}",
    "Scientists often discuss {word}",
]
# Contextos NOVOS (nunca usados no treino; palavra no meio da frase)
HELDOUT_TEMPLATES = [
    "Yesterday the students read a long paper on {word} in the library.",
    "Few people outside the field understand {word} very well.",
    "It is hard to explain {word} to a child.",
    "The conference included a talk on {word} and its applications.",
    "Many questions remain open about {word} today.",
]
# Moldes do teste funcional: prefixo + palavra + " " + gloss + "."
FUNC_PREFIXES = ["In science class we learned that", "According to the encyclopedia,",
                 "My teacher once explained that", "A short definition:"]
QA_PROMPTS = ["Question: What {g}? Answer:", "Q: What {g}?\nA:"]

for t in TRAIN_TEMPLATE_POOL + HELDOUT_TEMPLATES:
    assert t.count("{word}") == 1, t

# [Modelos: random, combined, param_wip, proc_focus_wip | Função: Define os 20 pares PT→EN de teste (não-cognatos, cognatos técnicos e abstratos) avaliados no Experimento 5 entre Qwen2.5 e GPT-2]
PT_EN_PAIRS = [
    # Grupo A: Não-Cognatos Científicos (raízes disjuntas entre PT e EN)
    ("cérebro", "brain", "non_cognate", {"neuro", "med", "bio"},
     "The organ inside the skull that controls the nervous system is the",
     "controls cognition and memory."),
    ("coração", "heart", "non_cognate", {"med", "bio"},
     "The muscular organ that pumps blood through the circulatory system is the",
     "pumps oxygen-rich blood through the arteries."),
    ("sangue", "blood", "non_cognate", {"med", "bio"},
     "The red liquid carrying oxygen and nutrients through vessels is",
     "carries oxygen via hemoglobin in red cells."),
    ("doença", "disease", "non_cognate", {"med", "bio"},
     "An abnormal condition affecting the body and studied in medicine is a",
     "requires accurate medical diagnosis and treatment."),
    ("estrela", "star", "non_cognate", {"astro", "phys"},
     "A luminous sphere of plasma held together by gravity in space is a",
     "shines by nuclear fusion in deep space."),
    ("terremoto", "earthquake", "non_cognate", {"earth", "phys"},
     "A sudden shaking of the ground caused by tectonic plates is an",
     "is recorded on a sensitive seismograph."),
    ("onda", "wave", "non_cognate", {"phys"},
     "A propagating disturbance that transfers energy through space or matter is a",
     "has wavelength, frequency, and amplitude."),
    ("árvore", "tree", "non_cognate", {"bio", "earth"},
     "A tall perennial woody plant with a trunk and leaves is a",
     "absorbs carbon dioxide and grows in the forest."),
    ("semente", "seed", "non_cognate", {"bio"},
     "The small reproductive structure of a plant capable of growing into a new plant is a",
     "germinates into a young plant in moist soil."),
    # Grupo B: Cognatos / Técnicos Científicos
    ("oxigênio", "oxygen", "cognate_tech", {"chem", "bio"},
     "The chemical element essential for respiration and released by plants is",
     "is released into the atmosphere during photosynthesis."),
    ("gravidade", "gravity", "cognate_tech", {"phys", "astro"},
     "The fundamental force that attracts masses toward the Earth and keeps planets in orbit is",
     "keeps planets revolving in stable orbits around stars."),
    ("neurônio", "neuron", "cognate_tech", {"neuro", "bio"},
     "The electrically excitable nerve cell that transmits signals in the brain is a",
     "transmits chemical and electrical signals across a synapse."),
    ("molécula", "molecule", "cognate_tech", {"chem", "bio"},
     "Two or more atoms bonded together chemically form a",
     "consists of atoms joined by chemical bonds."),
    ("elétron", "electron", "cognate_tech", {"phys", "chem"},
     "A negatively charged subatomic particle orbiting the atomic nucleus is an",
     "carries a negative electric charge in an atom."),
    ("fotossíntese", "photosynthesis", "cognate_tech", {"bio", "chem"},
     "The biological process by which plants convert sunlight and carbon dioxide into sugar is",
     "converts solar light energy into chemical energy."),
    # Grupo C: Palavras Gerais, Funcionais e Abstratas (disso, aquilo, como, sempre, portanto)
    ("disso", "thereof", "abstract_general", set(),
     "The researchers analyzed the phenomenon and the exact consequences",
     "remains clear from the evidence."),
    ("aquilo", "that", "abstract_general", set(),
     "When asked to identify the unknown cause, the scientist pointed directly to",
     "was the decisive factor in the experiment."),
    ("como", "how", "abstract_general", set(),
     "The textbook carefully demonstrates the mechanism and explains",
     "the physical process operates."),
    ("sempre", "always", "abstract_general", set(),
     "By conservation laws, total energy in an isolated system will",
     "remains conserved over time."),
    ("portanto", "therefore", "abstract_general", set(),
     "All premise tests succeeded under validation, and the hypothesis",
     "follows logically from the data."),
]

# [Modelos: random, combined, proc_focus_wip | Função: Define os 5 moldes contextuais ricos em Português compartilhados entre seleção de camada cross-lingual e Exp. 5]
PT_TEMPLATES = [
    "Em português, a palavra é {word}",
    "O significado em português do termo {word}",
    "No texto científico aparece {word}",
    "Um exemplo claro em português é {word}",
    "Na língua portuguesa usamos {word}",
]

# [Modelos: param_wip, proc_focus_wip | Função: Fornece 120 pares gerais PT→EN disjuntos (os 40 primeiros preservados para Δ_{PT→EN} de param_wip; todos os 120 usados no alinhamento local SALT-WIP e seleção de PT_BRIDGE_LAYER de proc_focus_wip)]
PT_EN_CAL_PAIRS = [
    # 40 pares originais (preservados em [:40] para reprodutibilidade exata de param_wip)
    ("casa", "house"), ("livro", "book"), ("tempo", "time"), ("dia", "day"),
    ("noite", "night"), ("mundo", "world"), ("cidade", "city"), ("escola", "school"),
    ("porta", "door"), ("mesa", "table"), ("carro", "car"), ("estrada", "road"),
    ("ideia", "idea"), ("forma", "form"), ("parte", "part"), ("lugar", "place"),
    ("vida", "life"), ("nome", "name"),
    ("grande", "large"), ("pequeno", "small"), ("novo", "new"), ("velho", "old"),
    ("bom", "good"), ("alto", "high"), ("longo", "long"), ("simples", "simple"),
    ("fazer", "make"), ("dizer", "say"), ("ver", "see"), ("saber", "know"),
    ("mudar", "change"), ("criar", "create"),
    ("porque", "because"), ("quando", "when"), ("onde", "where"), ("nunca", "never"),
    ("agora", "now"), ("também", "also"), ("ainda", "still"), ("muito", "very"),
    # 80 pares adicionais diversos (substantivos, materiais/natureza, adjetivos, verbos e conectivos)
    ("janela", "window"), ("parede", "wall"), ("teto", "ceiling"), ("chão", "floor"),
    ("chave", "key"), ("cadeira", "chair"), ("cama", "bed"), ("relógio", "clock"),
    ("papel", "paper"), ("caneta", "pen"), ("carta", "letter"), ("história", "story"),
    ("palavra", "word"), ("língua", "language"), ("voz", "voice"), ("som", "sound"),
    ("número", "number"), ("linha", "line"), ("círculo", "circle"), ("ponto", "point"),
    ("caminho", "path"), ("ponte", "bridge"), ("rua", "street"), ("campo", "field"),
    ("jardim", "garden"), ("praia", "beach"), ("pedra", "stone"), ("madeira", "wood"),
    ("vidro", "glass"), ("aço", "steel"), ("fogo", "fire"), ("neve", "snow"),
    ("pessoa", "person"), ("amigo", "friend"), ("família", "family"), ("criança", "child"),
    ("trabalho", "work"), ("dinheiro", "money"), ("lei", "law"), ("arte", "art"),
    ("música", "music"), ("verdade", "truth"),
    ("rápido", "fast"), ("lento", "slow"), ("forte", "strong"), ("fraco", "weak"),
    ("claro", "clear"), ("escuro", "dark"), ("quente", "warm"), ("frio", "cold"),
    ("cheio", "full"), ("vazio", "empty"), ("fácil", "easy"), ("difícil", "hard"),
    ("certo", "right"), ("verdadeiro", "true"), ("comum", "common"), ("diferente", "different"),
    ("pensar", "think"), ("sentir", "feel"), ("achar", "find"), ("dar", "give"),
    ("pegar", "take"), ("usar", "use"), ("mover", "move"), ("abrir", "open"),
    ("fechar", "close"), ("escrever", "write"), ("ler", "read"), ("ouvir", "hear"),
    ("mostrar", "show"), ("ajudar", "help"), ("seguir", "follow"), ("construir", "build"),
    ("antes", "before"), ("depois", "after"), ("durante", "during"), ("entre", "between"),
    ("sobre", "about"), ("contra", "against"),
]

_sci_words = {w.lower() for w, _, _ in TARGET_POOL} | {w.lower() for w, _ in ANCHOR_POOL}
_test_pt_en = {p[0].lower() for p in PT_EN_PAIRS} | {p[1].lower() for p in PT_EN_PAIRS}
_cal_pt_en = {p[0].lower() for p in PT_EN_CAL_PAIRS} | {p[1].lower() for p in PT_EN_CAL_PAIRS}
assert len(PT_EN_CAL_PAIRS) == 120, f"Esperados 120 pares em PT_EN_CAL_PAIRS, encontrados {len(PT_EN_CAL_PAIRS)}"
assert len({p[0].lower() for p in PT_EN_CAL_PAIRS}) == len(PT_EN_CAL_PAIRS), "Duplicata PT em PT_EN_CAL_PAIRS"
assert len({p[1].lower() for p in PT_EN_CAL_PAIRS}) == len(PT_EN_CAL_PAIRS), "Duplicata EN em PT_EN_CAL_PAIRS"
assert len(_cal_pt_en & (_sci_words | _test_pt_en)) == 0, f"Vazamento em PT_EN_CAL_PAIRS: {_cal_pt_en & (_sci_words | _test_pt_en)}"

# [Modelos: combined | Função: Configura otimização restrita por cosseno/ranking, ruído de inicialização por seed, frações de âncoras científicas e camada LAYER_MAIN no Qwen2.5]
# --- Hiperparâmetros do REGIME RESTRITO ---
TOP_K = 10
LR = 0.03
RANK_MARGIN = 0.10
LAMBDA_RANK = 1.0
INIT_NOISE = 0.10            # ruído relativo na inicialização (variação entre seeds)
CENTER_SPACES = True         # centraliza assinaturas do professor e embeddings do receptor
STANDARDIZE_RELATIONS = True # z-score das similaridades na loss de cosseno
FRACS = [0.3, 0.5, 0.7, 0.9] # fração de âncoras científicas usada no treino restrito
MAIN_FRAC = 0.7
MAIN_LAYER = "auto_semantic" # camada científica selecionada por cosseno vs GOLD (ex: 18 em φ=5)

# [Modelos: param_wip, proc_focus_wip | Função: Configura suporte compartilhado V_S ∩ V_T, branqueamento WIP e hiperparâmetros PARAM/Dual-Ridge/Adam (LAMBDA_FUNC_REG=0.0) de param_wip]
# K=8192 em φ=5 garante posto completo na covariância 5120D do Qwen2.5-14B (7373 treino / 819 validação)
PARAM_SUPPORT_SCHEDULE = {0: 1024, 1: 1536, 2: 2048, 3: 3072, 4: 5120, 5: 8192}
PARAM_PROTOS_SCHEDULE  = {0: 128,  1: 192,  2: 256,  3: 320,  4: 448,  5: 512}
PARAM_SCAN_SCHEDULE    = {0: 256,  1: 384,  2: 512,  3: 512,  4: 768,  5: 768}
PARAM_SUPPORT_K  = int(OVERRIDES.get("param_support_k", PARAM_SUPPORT_SCHEDULE[PHI]))
PARAM_NUM_PROTOS = int(OVERRIDES.get("param_num_protos", PARAM_PROTOS_SCHEDULE[PHI]))
PARAM_SCAN_K     = int(OVERRIDES.get("param_scan_k", PARAM_SCAN_SCHEDULE[PHI]))
PARAM_VAL_FRAC   = 0.10               # 10% de V_shared reservado para calibração sem vazamento (λ*, γ_norm, PARAM_LAYER)
WIP_SHRINKAGE_PARAM = 0.08            # shrinkage suave para covariância de posto completo
WIP_SHRINKAGE    = WIP_SHRINKAGE_PARAM
WIP_EPS          = 1e-4
PARAM_MIX_TEMP   = 1.0                # temperatura da mistura convexa P = softmax(Z / τ_P)
PARAM_NCE_TEMP   = 0.07               # temperatura afiada do InfoNCE simétrico para milhares de negativos
PARAM_COV_TEMP   = 0.25               # temperatura do soft k-means (L_cov)
PARAM_EPOCHS     = 120                # épocas para otimizar P sobre V_shared_train
PARAM_LR         = 0.05               # taxa de aprendizado da matriz de mistura P
PARAM_BATCH_SIZE = 1024               # mini-batch automático em L_cov e L_symNCE (eficiência em VRAM para K=8192)
LAMBDA_SYM_NCE   = 1.0
LAMBDA_COV       = 0.5
LAMBDA_ORTH      = 0.5
LAMBDA_LEN       = 0.2
PARAM_RIDGE_GRID = [1e-3, 1e-2, 0.05, 0.1, 0.3, 1.0, 3.0, 10.0]
PARAM_TARGET_EPOCHS = 120             # refinamento puro em espaço WIP-PARAM após inicialização Dual-Ridge
PARAM_TARGET_LR  = 0.01
PARAM_COS_WEIGHT = 0.25               # peso auxiliar de alinhamento nas coordenadas relativas WIP
LAMBDA_FUNC_REG  = 0.0                # ZERO ancoragem em E_INIT / E_PT_INIT para param_wip
PARAM_TEMPLATES = [
    "The meaning of the word {word}",
    "In English, the word {word}",
]
PARAM_PT_TEMPLATES = [
    "O significado da palavra {word}",
    "Em português, a palavra {word}",
]
for _tpl in PARAM_TEMPLATES + PARAM_PT_TEMPLATES + PT_TEMPLATES:
    assert _tpl.count("{word}") == 1, _tpl

# [Modelos: proc_focus_wip | Função: Configura ponte analítica de posto completo (Procrustes/Ridge WIP), reconstrução baricêntrica esparsa (FOCUS Sparsemax), fusão multi-camada (L18+L47) e alinhamento SALT-WIP do Exp. 5]
PROCRUSTES_RIDGE_GRID   = [0.0, 1e-2, 0.1, 0.5, 2.0, 10.0, 50.0]
FOCUS_TAU_GRID          = [0.02, 0.05, 0.10, 0.20, 0.40]
FOCUS_ETA_GRID          = [0.0, 0.15, 0.30, 0.50, 0.70, 0.85, 1.0]
MULTILAYER_SEM_WEIGHT   = 0.35
MULTILAYER_BETA_GRID    = [0.15, MULTILAYER_SEM_WEIGHT, 0.50]
SALT_CAL_TEMP           = 0.15
SALT_RIDGE_GRID         = [0.1, 1.0, 5.0, 20.0]

# [Modelos: random, combined, param_wip, proc_focus_wip | Função: Registra a lista de métodos treináveis e o objetivo principal da varredura de camadas]
OBJECTIVES = ["combined", "param_wip", "proc_focus_wip"]
LAYER_OBJECTIVE = "proc_focus_wip"
N_BOOT = 2000
print(f"Configuração (φ={PHI}): SUPPORT_K={PARAM_SUPPORT_K} | m_B={PARAM_NUM_PROTOS} | SCAN_K={PARAM_SCAN_K} | LAMBDA_FUNC_REG={LAMBDA_FUNC_REG}")


# ============================================================================
# SECTION: 3. Carregar modelos e preparar alvos/âncoras
# Source notebook cell: 9
# ============================================================================

# [Modelos: random, combined, param_wip, proc_focus_wip | Função: Carrega tokenizadores e pesos congelados de Qwen2.5 (professor) e GPT-2 (receptor), filtra alvos multi-token no GPT-2 e monta a matriz semântica GOLD]
teacher_tok = AutoTokenizer.from_pretrained(cfg.teacher_id)
student_tok = AutoTokenizer.from_pretrained(cfg.student_id)
if teacher_tok.pad_token is None:
    teacher_tok.pad_token = teacher_tok.eos_token
teacher_tok.padding_side = "right"
PAD_ID = student_tok.eos_token_id

load_kw = dict(torch_dtype=DTYPE, low_cpu_mem_usage=True)
if DEVICE.type == "cuda":
    load_kw["device_map"] = {"": 0}
teacher = AutoModelForCausalLM.from_pretrained(cfg.teacher_id, **load_kw).eval()
student = AutoModelForCausalLM.from_pretrained(cfg.student_id, **load_kw).eval()
for m in (teacher, student):
    for p in m.parameters():
        p.requires_grad_(False)

# --- alvos: multi-token no receptor; âncoras: não repetem alvos ---
valid_targets = [(w, d, g) for (w, d, g) in TARGET_POOL if len(student_tok(" " + w, add_special_tokens=False)["input_ids"]) > 1]
dropped = [w for (w, _, _) in TARGET_POOL if w not in {v[0] for v in valid_targets}]
if dropped:
    print("Descartados (já são token único no receptor):", dropped)
TARGET_ROWS = valid_targets[:cfg.n_targets]
if len(TARGET_ROWS) < cfg.n_targets:
    print(f"AVISO: só {len(TARGET_ROWS)} alvos válidos (pedidos {cfg.n_targets}).")
TARGETS = [r[0] for r in TARGET_ROWS]
anchor_rows = [(w, d) for (w, d) in ANCHOR_POOL if w not in TARGETS][:cfg.n_anchors]
ANCHORS = [r[0] for r in anchor_rows]
GLOSS = {r[0]: r[2] for r in TARGET_ROWS}
N_T, N_A = len(TARGETS), len(ANCHORS)
ALL_WORDS = TARGETS + ANCHORS

# gold independente de modelo: nº de domínios compartilhados
GOLD = np.array([[len(td & ad) for (_, ad) in anchor_rows] for (_, td, _) in TARGET_ROWS], dtype=float)
print(f"{N_T} alvos | {N_A} âncoras | {cfg.n_train_templates}/{len(TRAIN_TEMPLATE_POOL)} templates de treino por seed | "
      f"{len(HELDOUT_TEMPLATES)} contextos novos | {cfg.n_seeds} seeds")
print("Gold: fração de pares com relevância > 0 =", round(float((GOLD > 0).mean()), 3))


# ============================================================================
# SECTION: 4. Receptor: inicialização, vocabulário compartilhado ($V_S \cap V_T$), WIP inversível e `Sparsemax`
# Source notebook cell: 11
# ============================================================================

# [Modelos: random, combined, param_wip, proc_focus_wip | Função: Calcula a média dos embeddings dos subtokens nativos no GPT-2 para âncoras científicas (avaliação e treino restrito) e inicialização interna E_INIT]
@torch.no_grad()
def piece_mean(word, W):
    ids = student_tok(" " + word, add_special_tokens=False)["input_ids"]
    return W[ids].float().mean(0)

# [Modelos: param_wip, proc_focus_wip (e diagnóstico radial WIP em random, combined) | Função: Calcula operador de branqueamento simétrico WIP (L = Σ^{-1/2}/√d via SVD fina ou eigh), aplica a projeção branqueada em Qwen2.5/GPT-2 e fornece o inverso analítico exato (unwhiten) preservando norma nativa/livre]
def fit_whitener(X_ref, shrinkage=WIP_SHRINKAGE_PARAM, eps=WIP_EPS):
    """Ajusta o operador de branqueamento simétrico L = Σ^(-1/2) / sqrt(d) com shrinkage e suporte a eigh quando N > d."""
    X_ref = X_ref.float()
    N, d = X_ref.shape
    mu = X_ref.mean(0, keepdim=True) if CENTER_SPACES else torch.zeros(1, d, device=X_ref.device)
    Xc = X_ref - mu
    dof = max(N - 1, 1)
    var_mean = (Xc.pow(2).sum() / (dof * d)).clamp(min=eps)
    base_scale = shrinkage * var_mean + eps
    scale_factor = math.sqrt((1.0 - shrinkage) / dof) / math.sqrt(base_scale)
    if N > d:
        cov_s = (Xc.T @ Xc) * (scale_factor * scale_factor)
        cov_s = 0.5 * (cov_s + cov_s.T)
        evals, evecs = torch.linalg.eigh(cov_s)
        S_val = evals.clamp(min=0.0).sqrt()
        Vt = evecs.T
    else:
        _, S_val, Vt = torch.linalg.svd(Xc * scale_factor, full_matrices=False)
    root = torch.sqrt(1.0 + S_val.pow(2))
    gain = 1.0 - 1.0 / root
    inv_gain = root - 1.0
    inv_norm = 1.0 / (torch.sqrt(base_scale) * math.sqrt(d))
    return {"mu": mu, "Vt": Vt, "gain": gain, "inv_gain": inv_gain, "inv_norm": inv_norm, "d": d}

def apply_whitener(X, w_stats):
    """Retorna L_i (X - μ_i) no espaço branqueado, preservando norma discriminativa e invariância afim."""
    Xc = X.float() - w_stats["mu"]
    proj = (Xc @ w_stats["Vt"].T) * w_stats["gain"].unsqueeze(0)
    return (Xc - proj @ w_stats["Vt"]) * w_stats["inv_norm"]

def unwhiten(X_w, w_stats):
    """Inverso analítico exato de apply_whitener: retorna X = μ_i + L_i^(-1) X_w para liberar a norma do vetor no receptor."""
    Y = X_w.float() / w_stats["inv_norm"]
    proj = (Y @ w_stats["Vt"].T) * w_stats["inv_gain"].unsqueeze(0)
    return (Y + proj @ w_stats["Vt"]) + w_stats["mu"]

# [Modelos: proc_focus_wip | Função: Projeta scores no simplex esparso Δ^{K-1} (Sparsemax) e calibra o raio centrado pela norma nativa ponderada dos vizinhos ativos no GPT-2]
def sparsemax(logits, dim=-1):
    """Projeção euclidiana exata no simplex Δ^{K-1} (Martins & Astudillo, ICML 2016)."""
    z = logits.float()
    z = z - z.max(dim=dim, keepdim=True).values
    z_sorted, _ = torch.sort(z, dim=dim, descending=True)
    k_idx = torch.arange(1, z.shape[dim] + 1, device=z.device, dtype=z.dtype)
    view_shape = [1] * z.ndim
    view_shape[dim] = -1
    k_idx = k_idx.view(view_shape)
    cumsum = torch.cumsum(z_sorted, dim=dim)
    support = (1.0 + k_idx * z_sorted) > cumsum
    k_z = support.sum(dim=dim, keepdim=True).clamp(min=1)
    tau = (cumsum.gather(dim, k_z - 1) - 1.0) / k_z.to(z.dtype)
    return torch.clamp(z - tau, min=0.0)

def match_local_norm(V_raw, weights, E_ref, mu_ref, eps=1e-6):
    """Ajusta a norma centrada de V_raw pela média ponderada das normas nativas dos vizinhos ativos."""
    ref_norms = (E_ref.float() - mu_ref.float()).norm(dim=1)
    r_nat = (weights.float() @ ref_norms).unsqueeze(1)
    Vc = V_raw.float() - mu_ref.float()
    v_norm = Vc.norm(dim=1, keepdim=True).clamp(min=eps)
    return mu_ref.float() + r_nat * (Vc / v_norm)

# [Modelos: param_wip, proc_focus_wip | Função: Constrói o vocabulário único compartilhado V_S ∩ V_T entre GPT-2 e Qwen2.5 livre de vazamento dos alvos/âncoras e pares do Exp. 5]
def build_shared_vocabulary(s_tok, t_tok, orig_vocab, forbidden_words, max_k):
    """Seleciona tokens únicos limpos compartilhados por ambos os modelos, estratificados por frequência BPE."""
    prelim = []
    for tid in range(orig_vocab):
        raw = s_tok.decode([tid])
        if not raw.startswith(" "):
            continue
        w = raw[1:]
        if not (2 <= len(w) <= 18 and w.isascii() and w.isalpha() and w.islower()):
            continue
        if w in forbidden_words:
            continue
        prelim.append((tid, w))

    texts = [" " + w for _, w in prelim]
    s_enc = s_tok(texts, add_special_tokens=False)["input_ids"]
    t_enc = t_tok(texts, add_special_tokens=False)["input_ids"]
    cands, seen = [], set()
    for (tid, w), s_ids, t_ids in zip(prelim, s_enc, t_enc):
        if len(s_ids) == 1 and s_ids[0] == tid and len(t_ids) == 1 and w not in seen:
            seen.add(w)
            cands.append((tid, w))

    total_pool = len(cands)
    if total_pool > max_k:
        # Metade do núcleo mais frequente (inclui palavras abstratas/funcionais e lexicais básicas) + metade estratificada
        n_core = max_k // 2
        n_tail = max_k - n_core
        tail_idx = np.linspace(n_core, total_pool - 1, num=n_tail, dtype=int)
        chosen = cands[:n_core] + [cands[i] for i in tail_idx]
    else:
        chosen = cands
    return [w for _, w in chosen], [tid for tid, _ in chosen], total_pool

FORBIDDEN_SHARED_WORDS = set()
for _w in TARGETS + ANCHORS:
    FORBIDDEN_SHARED_WORDS.add(_w.lower())
for _row in PT_EN_PAIRS:
    FORBIDDEN_SHARED_WORDS.add(_row[0].lower())
    FORBIDDEN_SHARED_WORDS.add(_row[1].lower())
    for _part in _row[1].lower().split():
        FORBIDDEN_SHARED_WORDS.add(_part)
for _wpt, _wen in PT_EN_CAL_PAIRS:
    FORBIDDEN_SHARED_WORDS.add(_wpt.lower())
    FORBIDDEN_SHARED_WORDS.add(_wen.lower())

W0 = student.get_input_embeddings().weight.detach()
ORIG_VOCAB, HS = W0.shape
SHARED_WORDS, SHARED_S_IDS, TOTAL_SHARED_POOL = build_shared_vocabulary(
    student_tok, teacher_tok, ORIG_VOCAB, FORBIDDEN_SHARED_WORDS, PARAM_SUPPORT_K
)
K_SHARED = len(SHARED_WORDS)
PARAM_NUM_PROTOS_EFF = min(PARAM_NUM_PROTOS, max(32, int(0.8 * K_SHARED * (1.0 - PARAM_VAL_FRAC))))
assert len({w.lower() for w in SHARED_WORDS} & FORBIDDEN_SHARED_WORDS) == 0, "Vazamento detectado no vocabulário compartilhado!"

# [Modelos: param_wip, proc_focus_wip | Função: Extrai embeddings nativos puros do GPT-2 (W0) para todo o vocabulário compartilhado V_shared]
E_SHARED_S = W0[SHARED_S_IDS].float().to(DEVICE)                      # [K_shared, Hs] embeddings nativos puros (zero subword)
# [Modelos: random, combined, param_wip, proc_focus_wip | Função: Constrói matrizes de referência E_ANCH/A_C no GPT-2 (treino restrito e avaliação geométrica), inicialização interna E_INIT e casca fixa C_REF para random/combined]
E_ANCH = torch.stack([piece_mean(a, W0) for a in ANCHORS]).to(DEVICE)   # [A, Hs] âncoras científicas (benchmark & regime restrito)
E_INIT = torch.stack([piece_mean(t, W0) for t in TARGETS]).to(DEVICE)   # [T, Hs]
MU = torch.cat([E_ANCH, E_INIT]).mean(0) if CENTER_SPACES else torch.zeros(HS, device=DEVICE)
A_C = F.normalize(E_ANCH - MU, dim=1)                                    # âncoras no espaço centralizado (cosseno restrito)
C_REF = (E_INIT - MU).norm(dim=1)                                        # escala fixa para o regime restrito

# [Modelos: param_wip, proc_focus_wip | Função: Particiona V_shared em treino (90%) e validação sem vazamento (10%), ajustando STUDENT_SHARED_WHITENER no GPT-2]
def split_shared_indices(split_seed, val_frac=PARAM_VAL_FRAC):
    """Divide V_shared estratificadamente em 90% treino / 10% validação sem vazamento para o PARAM+WIP."""
    rs_s = np.random.RandomState(7000 + int(split_seed))
    n_va = max(32, min(int(round(val_frac * K_SHARED)), K_SHARED // 4))
    perm_s = rs_s.permutation(K_SHARED)
    return np.sort(perm_s[n_va:]), np.sort(perm_s[:n_va])

SHARED_TR_IDX, SHARED_VA_IDX = split_shared_indices(0)
STUDENT_SHARED_WHITENER = fit_whitener(E_SHARED_S[SHARED_TR_IDX], shrinkage=WIP_SHRINKAGE_PARAM)
STUDENT_WHITENER = STUDENT_SHARED_WHITENER
A_WIP_S = apply_whitener(E_ANCH, STUDENT_SHARED_WHITENER)

_inv_err = (unwhiten(apply_whitener(E_ANCH, STUDENT_SHARED_WHITENER), STUDENT_SHARED_WHITENER) - E_ANCH.float()).abs().max().item()
assert _inv_err < 1e-4, f"Erro inesperado em unwhiten: {_inv_err}"
print(f"V_shared = {K_SHARED}/{TOTAL_SHARED_POOL} tokens (treino={len(SHARED_TR_IDX)}, val={len(SHARED_VA_IDX)}, m_B={PARAM_NUM_PROTOS_EFF}) | unwhiten err={_inv_err:.2e}")

# [Modelos: random, combined, param_wip, proc_focus_wip | Função: Expande matriz de embeddings do GPT-2 com novos tokens congelando o restante da rede e injeta os vetores treinados em set_new_rows]
old_rows_snapshot = W0[:ORIG_VOCAB].detach().cpu().clone()
try:
    student.resize_token_embeddings(ORIG_VOCAB + N_T, mean_resizing=False)
except TypeError:
    student.resize_token_embeddings(ORIG_VOCAB + N_T)
for p in student.parameters():
    p.requires_grad_(False)
NEW_IDS = list(range(ORIG_VOCAB, ORIG_VOCAB + N_T))
tied = student.get_output_embeddings().weight.data_ptr() == student.get_input_embeddings().weight.data_ptr()
print(f"Vocab: {ORIG_VOCAB} -> {ORIG_VOCAB + N_T} | hidden receptor: {HS} | weight tying: {tied}")

@torch.no_grad()
def set_new_rows(V):
    """Grava os vetores [N_T, Hs] nas linhas dos tokens novos (e na lm_head, se não houver tying)."""
    emb = student.get_input_embeddings().weight
    emb[NEW_IDS[0]:NEW_IDS[-1] + 1].copy_(V.to(emb.device, emb.dtype))
    head = student.get_output_embeddings().weight
    if head.data_ptr() != emb.data_ptr():
        head[NEW_IDS[0]:NEW_IDS[-1] + 1].copy_(V.to(head.device, head.dtype))

# [Modelos: random, combined | Função: Normaliza direção e fixa norma na casca esférica C_REF no GPT-2 (não aplicado aos métodos WIP irrestritos)]
def finalize(V):
    """Mantém a direção aprendida e restaura a casca esférica C_REF (usada no regime restrito; métodos WIP irrestritos mantêm norma livre/nativa)."""
    return MU + C_REF.unsqueeze(1) * F.normalize(V - MU, dim=1)

# [Modelos: random, combined, param_wip, proc_focus_wip | Função: Calcula similaridade cosseno centralizada padrão no GPT-2 para avaliar todos os métodos de forma idêntica]
def student_scores(V, anchor_idx=None):
    A = A_C if anchor_idx is None else A_C[torch.as_tensor(anchor_idx, device=DEVICE)]
    return F.normalize(V - MU, dim=1) @ A.T

# [Modelos: param_wip, proc_focus_wip | Função: Calcula produto interno branqueado WIP no espaço do GPT-2 usando STUDENT_SHARED_WHITENER]
def student_wip_scores(V, anchor_idx=None, custom_anchors_wip=None):
    """Produto Interno Branqueado (WIP) no espaço do receptor: <L_S(V - μ_S), L_S(A - μ_S)>."""
    V_w = apply_whitener(V, STUDENT_SHARED_WHITENER)
    if custom_anchors_wip is not None:
        return V_w @ custom_anchors_wip.T
    A_w = A_WIP_S if anchor_idx is None else A_WIP_S[torch.as_tensor(anchor_idx, device=DEVICE)]
    return V_w @ A_w.T


# ============================================================================
# SECTION: 5. Professor: assinaturas científicas (`LAYER_MAIN`), vocabulário compartilhado (`PARAM_LAYER` + `LAYER_MAIN`) e camada cross-lingual (`PT_BRIDGE_LAYER`)
# Source notebook cell: 13
# ============================================================================

# [Modelos: combined, param_wip, proc_focus_wip | Função: Localiza camadas MLP do professor (Qwen2.5) e prepara extração de assinaturas de ativação]
def get_mlps(model):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return [l.mlp for l in model.model.layers]
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return [b.mlp for b in model.transformer.h]
    raise RuntimeError("Estrutura desconhecida: adapte get_mlps() com model.named_modules().")

TEACHER_MLPS = get_mlps(teacher)
N_LAYERS = len(TEACHER_MLPS)
LAYERS = list(range(N_LAYERS)) if N_LAYERS <= 28 else sorted(set(list(range(0, N_LAYERS, 2)) + [N_LAYERS - 1]))
print(f"Camadas MLP do professor: {N_LAYERS} (varredura = {len(LAYERS)} camadas)")

# [Modelos: combined, proc_focus_wip | Função: Extrai ativações MLP das 48 camadas do Qwen2.5 nas palavras e moldes científicos de treino/contextos novos]
@torch.inference_mode()
def extract_signatures(words, templates, batch_size=32):
    jobs = []
    for wi, w in enumerate(words):
        for ti, tpl in enumerate(templates):
            pre, post = tpl.split("{word}")
            pos = len(teacher_tok(pre + w, add_special_tokens=False)["input_ids"]) - 1
            jobs.append((wi, ti, pre + w + post, pos))
    H = teacher.config.hidden_size
    out = torch.empty(len(words), len(templates), N_LAYERS, H, dtype=torch.float32)
    for s in range(0, len(jobs), batch_size):
        chunk = jobs[s:s + batch_size]
        enc = teacher_tok([j[2] for j in chunk], return_tensors="pt", padding=True, add_special_tokens=False)
        enc = {k: v.to(DEVICE) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
        pos = torch.tensor([j[3] for j in chunk], device=DEVICE)
        ar = torch.arange(len(chunk), device=DEVICE)
        buf = [None] * N_LAYERS
        def mk(i):
            def hook(mod, inp, o):
                o = o[0] if isinstance(o, tuple) else o
                buf[i] = o[ar, pos].float()
            return hook
        handles = [m.register_forward_hook(mk(i)) for i, m in enumerate(TEACHER_MLPS)]
        try:
            teacher.base_model(**enc, use_cache=False)
        finally:
            for h in handles:
                h.remove()
        acts = torch.stack(buf, dim=1)
        if not torch.isfinite(acts).all():
            raise FloatingPointError("Ativações não finitas no professor (overflow em fp16). Reduza MODEL_SCALE ou use GPU com bf16.")
        acts = acts.cpu()
        for b, (wi, ti, _, _) in enumerate(chunk):
            out[wi, ti] = acts[b]
    return out

# [Modelos: param_wip, proc_focus_wip | Função: Extrai média on-the-fly em camada MLP única do Qwen2.5 para suportar K=8192 de V_shared, alvos e pares de calibração PT→EN]
@torch.inference_mode()
def extract_single_layer_mean(words, templates, layer_idx, batch_size=64):
    """Extrai a média sobre `templates` apenas na camada MLP `layer_idx` ([W, H_T] float32 na CPU)."""
    H = teacher.config.hidden_size
    out = torch.zeros(len(words), H, dtype=torch.float32)
    jobs = []
    for wi, w in enumerate(words):
        for tpl in templates:
            pre, post = tpl.split("{word}")
            pos = len(teacher_tok(pre + w, add_special_tokens=False)["input_ids"]) - 1
            jobs.append((wi, pre + w + post, pos))
    for s in range(0, len(jobs), batch_size):
        chunk = jobs[s:s + batch_size]
        enc = teacher_tok([j[1] for j in chunk], return_tensors="pt", padding=True, add_special_tokens=False)
        enc = {k: v.to(DEVICE) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
        pos = torch.tensor([j[2] for j in chunk], device=DEVICE)
        ar = torch.arange(len(chunk), device=DEVICE)
        holder = [None]
        def _hk(mod, inp, o):
            o = o[0] if isinstance(o, tuple) else o
            holder[0] = o[ar, pos].float()
        h_ref = TEACHER_MLPS[layer_idx].register_forward_hook(_hk)
        try:
            teacher.base_model(**enc, use_cache=False)
        finally:
            h_ref.remove()
        acts = holder[0]
        if not torch.isfinite(acts).all():
            raise FloatingPointError("Ativações não finitas na extração de camada única.")
        acts_cpu = acts.cpu()
        for b, (wi, _, _) in enumerate(chunk):
            out[wi] += acts_cpu[b]
    return out / float(len(templates))

# [Modelos: param_wip, proc_focus_wip | Função: Extrai ativações médias nas camadas candidatas do Qwen2.5 em V_shared e PT_EN_CAL_PAIRS para seleção de PARAM_LAYER, PT_BRIDGE_LAYER e varredura do Exp. 4]
@torch.inference_mode()
def extract_scan_layers_mean(words, templates, layer_indices, batch_size=64):
    """Extrai média sobre `templates` nas camadas `layer_indices` ([W, L_scan, H_T] float16 na CPU)."""
    H = teacher.config.hidden_size
    L_s = len(layer_indices)
    out = torch.zeros(len(words), L_s, H, dtype=torch.float32)
    jobs = []
    for wi, w in enumerate(words):
        for tpl in templates:
            pre, post = tpl.split("{word}")
            pos = len(teacher_tok(pre + w, add_special_tokens=False)["input_ids"]) - 1
            jobs.append((wi, pre + w + post, pos))
    for s in range(0, len(jobs), batch_size):
        chunk = jobs[s:s + batch_size]
        enc = teacher_tok([j[1] for j in chunk], return_tensors="pt", padding=True, add_special_tokens=False)
        enc = {k: v.to(DEVICE) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
        pos = torch.tensor([j[2] for j in chunk], device=DEVICE)
        ar = torch.arange(len(chunk), device=DEVICE)
        buf = [None] * L_s
        def _mk(li):
            def _hk(mod, inp, o):
                o = o[0] if isinstance(o, tuple) else o
                buf[li] = o[ar, pos].float()
            return _hk
        handles = [TEACHER_MLPS[layer].register_forward_hook(_mk(li)) for li, layer in enumerate(layer_indices)]
        try:
            teacher.base_model(**enc, use_cache=False)
        finally:
            for h in handles:
                h.remove()
        acts = torch.stack(buf, dim=1)
        if not torch.isfinite(acts).all():
            raise FloatingPointError("Ativações não finitas na varredura de camadas.")
        acts_cpu = acts.cpu()
        for b, (wi, _, _) in enumerate(chunk):
            out[wi] += acts_cpu[b]
    return (out / float(len(templates))).half()

t0 = time.time()
SIG_TRAIN = extract_signatures(ALL_WORDS, TRAIN_TEMPLATE_POOL)
SIG_HELD = extract_signatures(ALL_WORDS, HELDOUT_TEMPLATES)
print(f"Assinaturas científicas (Regime Restrito): treino {tuple(SIG_TRAIN.shape)} | ctx novos {tuple(SIG_HELD.shape)} | {time.time()-t0:.1f}s")

# [Modelos: combined, proc_focus_wip | Função: Calcula matriz de relações cosseno alvo×âncora no Qwen2.5 e seleciona LAYER_MAIN sem vazamento contra GOLD]
_REL_CACHE = {}
def teacher_rel(sig, key, tmpl_idx, layer):
    """Relações alvo×âncora [T, A] (cosseno entre assinaturas) para o Regime Restrito."""
    ck = (key, tuple(tmpl_idx), layer)
    if ck not in _REL_CACHE:
        x = sig[:, :, layer][:, list(tmpl_idx)].mean(1).to(DEVICE).float()
        if CENTER_SPACES:
            x = x - x.mean(0, keepdim=True)
        x = F.normalize(x, dim=1)
        _REL_CACHE[ck] = (x[:N_T] @ x[N_T:].T).cpu()
    return _REL_CACHE[ck]

def select_best_semantic_layer():
    """Seleciona sem vazamento a camada científica de maior teto contra GOLD (Regime Restrito)."""
    from scipy.stats import rankdata
    all_tmpls = tuple(range(len(TRAIN_TEMPLATE_POOL)))
    best_l, best_sp = 0, -1.0
    for l in range(N_LAYERS):
        rel_l = teacher_rel(SIG_TRAIN, "layer_scan", all_tmpls, l).numpy()
        sps = []
        for i in range(N_T):
            ra, rb = rankdata(rel_l[i]), rankdata(GOLD[i])
            if ra.std() > 0 and rb.std() > 0:
                sps.append(float(np.corrcoef(ra, rb)[0, 1]))
        mean_sp = float(np.mean(sps)) if sps else -1.0
        if mean_sp > best_sp:
            best_sp, best_l = mean_sp, l
    return best_l, best_sp

if MAIN_LAYER == "auto_semantic":
    LAYER_MAIN, _auto_sp = select_best_semantic_layer()
    print(f"LAYER_MAIN (Regime Restrito via GOLD): {LAYER_MAIN}/{N_LAYERS-1} (Spearman_gold = {_auto_sp:.3f})")
else:
    LAYER_MAIN = int(MAIN_LAYER) % N_LAYERS
    print("LAYER_MAIN (Regime Restrito):", LAYER_MAIN)

# [Modelos: param_wip, proc_focus_wip | Função: Seleciona subconjunto estratificado de V_shared, descobre PARAM_LAYER e PT_BRIDGE_LAYER sem vazamento e extrai representações completas em PARAM_LAYER, LAYER_MAIN e PT_BRIDGE_LAYER]
SCAN_SUB_IDX = np.linspace(0, K_SHARED - 1, num=min(PARAM_SCAN_K, K_SHARED), dtype=int)
SCAN_WORDS = [SHARED_WORDS[i] for i in SCAN_SUB_IDX]
t1 = time.time()
SIG_SHARED_SCAN = extract_scan_layers_mean(SCAN_WORDS, [PARAM_TEMPLATES[0]], LAYERS, batch_size=64)
X_T_TARGETS_SCAN = extract_scan_layers_mean(TARGETS, [PARAM_TEMPLATES[0]], LAYERS, batch_size=32)
print(f"Varredura V_shared: {tuple(SIG_SHARED_SCAN.shape)} | {time.time()-t1:.1f}s")

def _kmeanspp_pick(Xw, m, seed=42):
    K = Xw.shape[0]
    m = min(m, K)
    rng = torch.Generator(device=Xw.device).manual_seed(int(seed))
    idx = [int(torch.randint(K, (1,), generator=rng, device=Xw.device).item())]
    min_d2 = (Xw - Xw[idx[0]]).pow(2).sum(dim=1)
    for _ in range(1, m):
        probs = (min_d2 / min_d2.sum().clamp(min=1e-12)).clamp(min=0.0)
        nxt = int(torch.multinomial(probs, 1, generator=rng).item())
        idx.append(nxt)
        min_d2 = torch.minimum(min_d2, (Xw - Xw[nxt]).pow(2).sum(dim=1))
    return torch.tensor(idx, dtype=torch.long, device=Xw.device)

def select_param_best_layer():
    """Seleciona sem vazamento a camada ótima para PARAM+WIP via MRR cross-space em V_shared_val."""
    n_sc = len(SCAN_SUB_IDX)
    rs_l = np.random.RandomState(4242)
    perm_l = rs_l.permutation(n_sc)
    n_va = max(32, min(int(round(0.15 * n_sc)), n_sc // 4))
    va_l, tr_l = np.sort(perm_l[:n_va]), np.sort(perm_l[n_va:])
    X_S_sc = E_SHARED_S[SCAN_SUB_IDX]
    X_S_tr, X_S_va = X_S_sc[tr_l], X_S_sc[va_l]
    w_S_l = fit_whitener(X_S_tr, shrinkage=WIP_SHRINKAGE_PARAM)
    X_S_tr_w = apply_whitener(X_S_tr, w_S_l)
    m_sc = min(192, len(tr_l) // 2)
    I_m = torch.eye(m_sc, device=DEVICE)
    XS_va_u = F.normalize(X_S_va - w_S_l["mu"], dim=1)
    med_idx = _kmeanspp_pick(X_S_tr_w, m_sc, seed=11)

    layer_scores = []
    for li, layer in enumerate(LAYERS):
        X_T_sc = SIG_SHARED_SCAN[:, li].to(DEVICE).float()
        X_T_tr, X_T_va = X_T_sc[tr_l], X_T_sc[va_l]
        w_T_l = fit_whitener(X_T_tr, shrinkage=WIP_SHRINKAGE_PARAM)
        X_T_tr_w = apply_whitener(X_T_tr, w_T_l)
        X_T_va_w = apply_whitener(X_T_va, w_T_l)

        # Mini-PARAM rápido (35 passos) para avaliar o alinhamento geométrico real da camada
        d2_init = torch.cdist(X_S_tr_w[med_idx], X_S_tr_w, p=2).pow(2)
        Z = nn.Parameter(-3.0 * (d2_init / d2_init.median().clamp(min=1e-4)))
        opt_z = torch.optim.Adam([Z], lr=0.08)
        lbl = torch.arange(len(tr_l), device=DEVICE)
        for _ in range(35):
            opt_z.zero_grad()
            P = F.softmax(Z / PARAM_MIX_TEMP, dim=1)
            PT, PS = P @ X_T_tr_w, P @ X_S_tr_w
            rrT, rrS = F.normalize(X_T_tr_w @ PT.T, dim=1), F.normalize(X_S_tr_w @ PS.T, dim=1)
            logits = (rrT @ rrS.T) / PARAM_NCE_TEMP
            PTn, PSn = F.normalize(PT, dim=1), F.normalize(PS, dim=1)
            loss_l = 0.5 * (F.cross_entropy(logits, lbl) + F.cross_entropy(logits.T, lbl)) + \
                     0.3 * 0.5 * ((PTn @ PTn.T - I_m).pow(2).mean() + (PSn @ PSn.T - I_m).pow(2).mean())
            loss_l.backward(); opt_z.step()

        with torch.no_grad():
            P_f = F.softmax(Z / PARAM_MIX_TEMP, dim=1)
            A_T_l, A_S_l = P_f @ X_T_tr_w, P_f @ X_S_tr_w
            R_T_tr, R_S_tr = X_T_tr_w @ A_T_l.T, X_S_tr_w @ A_S_l.T
            c_l = (R_S_tr * R_T_tr).sum() / R_T_tr.pow(2).sum().clamp(min=1e-8)
            r_T_va = c_l * (X_T_va_w @ A_T_l.T)
            G_S_l = A_S_l @ A_S_l.T
            best_mrr, best_cos = -1.0, -1.0
            for lam in (0.05, 0.3, 1.0):
                V_w = r_T_va @ torch.linalg.solve(G_S_l + lam * I_m, A_S_l)
                V_hat = unwhiten(V_w, w_S_l)
                V_u = F.normalize(V_hat - w_S_l["mu"], dim=1)
                sim = V_u @ XS_va_u.T
                ranks = 1 + (sim > sim.diag().unsqueeze(1)).sum(dim=1)
                mrr = float((1.0 / ranks.float()).mean().item())
                cos_m = float(sim.diag().mean().item())
                if mrr > best_mrr:
                    best_mrr, best_cos = mrr, cos_m
            layer_scores.append((best_mrr, best_cos, layer))

    layer_scores.sort(key=lambda x: (x[0], x[1]), reverse=True)
    top_preview = [(l, round(mrr, 3), round(cos, 3)) for mrr, cos, l in layer_scores[:5]]
    print(f"Top-5 camadas para PARAM+WIP (layer, MRR_val, Cos_val): {top_preview}")
    return layer_scores[0][2], layer_scores[0][0], layer_scores[0][1]

PARAM_LAYER, _pw_mrr, _pw_cos = select_param_best_layer()
print(f"PARAM_LAYER selecionada automaticamente: {PARAM_LAYER}/{N_LAYERS-1} (MRR_val={_pw_mrr:.3f}, Cos_val={_pw_cos:.3f}) | LAYER_MAIN (combined) = {LAYER_MAIN}")

# Extrai TODOS os K_SHARED (até 8192 em φ=5) em PARAM_LAYER e na camada semântica LAYER_MAIN (média on-the-fly = ~168 MB RAM cada)
t2 = time.time()
X_T_SHARED_MAIN = extract_single_layer_mean(SHARED_WORDS, PARAM_TEMPLATES, PARAM_LAYER, batch_size=64)
X_T_TARGETS_PARAM = extract_single_layer_mean(TARGETS, PARAM_TEMPLATES, PARAM_LAYER, batch_size=32)

# [Modelos: proc_focus_wip | Função: Extrai representações na camada semântica LAYER_MAIN para fusão multi-camada (L_sem + L_lex) e seleciona PT_BRIDGE_LAYER sem vazamento]
if int(LAYER_MAIN) == int(PARAM_LAYER):
    X_T_SHARED_SEM = X_T_SHARED_MAIN
    X_T_TARGETS_SEM = X_T_TARGETS_PARAM
else:
    X_T_SHARED_SEM = extract_single_layer_mean(SHARED_WORDS, PARAM_TEMPLATES, LAYER_MAIN, batch_size=64)
    X_T_TARGETS_SEM = extract_single_layer_mean(TARGETS, PARAM_TEMPLATES, LAYER_MAIN, batch_size=32)

SIG_PT_CAL_SCAN = extract_scan_layers_mean([p[0] for p in PT_EN_CAL_PAIRS], PT_TEMPLATES, LAYERS, batch_size=32)
SIG_EN_CAL_SCAN = extract_scan_layers_mean([p[1] for p in PT_EN_CAL_PAIRS], PARAM_TEMPLATES, LAYERS, batch_size=32)

def select_crosslingual_layer():
    """Seleciona sem vazamento a camada ótima para tradução PT→EN usando exclusivamente PT_EN_CAL_PAIRS."""
    n_cal = len(PT_EN_CAL_PAIRS)
    rs_pt = np.random.RandomState(4343)
    perm_pt = rs_pt.permutation(n_cal)
    n_va = max(16, min(int(round(0.20 * n_cal)), n_cal // 3))
    va_pt, tr_pt = np.sort(perm_pt[:n_va]), np.sort(perm_pt[n_va:])
    scores_pt = []
    for li, layer in enumerate(LAYERS):
        X_pt_l = SIG_PT_CAL_SCAN[:, li].to(DEVICE).float()
        X_en_l = SIG_EN_CAL_SCAN[:, li].to(DEVICE).float()
        X_pt_tr, X_pt_va = X_pt_l[tr_pt], X_pt_l[va_pt]
        X_en_tr, X_en_va = X_en_l[tr_pt], X_en_l[va_pt]
        w_pt_l = fit_whitener(X_pt_tr, shrinkage=WIP_SHRINKAGE_PARAM)
        w_en_l = fit_whitener(X_en_tr, shrinkage=WIP_SHRINKAGE_PARAM)
        X_pt_tr_w = apply_whitener(X_pt_tr, w_pt_l)
        X_pt_va_w = apply_whitener(X_pt_va, w_pt_l)
        X_en_tr_w = apply_whitener(X_en_tr, w_en_l)
        X_en_va_w = apply_whitener(X_en_va, w_en_l)
        sim_cal = (F.normalize(X_pt_va_w, dim=1) @ F.normalize(X_pt_tr_w, dim=1).T) / SALT_CAL_TEMP
        w_salt = F.softmax(sim_cal, dim=1)
        X_pt_mapped = X_pt_va_w + w_salt @ (X_en_tr_w - X_pt_tr_w)
        sim_ev = F.normalize(X_pt_mapped, dim=1) @ F.normalize(X_en_va_w, dim=1).T
        ranks = 1 + (sim_ev > sim_ev.diag().unsqueeze(1)).sum(dim=1)
        mrr = float((1.0 / ranks.float()).mean().item())
        cos_m = float(sim_ev.diag().mean().item())
        scores_pt.append((mrr + 0.25 * cos_m, mrr, cos_m, layer))
    scores_pt.sort(reverse=True)
    top5_pt = [(l, round(mrr, 3), round(cos, 3)) for _, mrr, cos, l in scores_pt[:5]]
    print(f"Top-5 camadas cross-linguais PT→EN (layer, MRR_cal, Cos_cal): {top5_pt}")
    return scores_pt[0][3], scores_pt[0][1], scores_pt[0][2]

PT_BRIDGE_LAYER, _pt_mrr, _pt_cos = select_crosslingual_layer()
if int(PT_BRIDGE_LAYER) == int(PARAM_LAYER):
    X_T_SHARED_PT_BRIDGE = X_T_SHARED_MAIN
elif int(PT_BRIDGE_LAYER) == int(LAYER_MAIN):
    X_T_SHARED_PT_BRIDGE = X_T_SHARED_SEM
else:
    X_T_SHARED_PT_BRIDGE = extract_single_layer_mean(SHARED_WORDS, PARAM_TEMPLATES, PT_BRIDGE_LAYER, batch_size=64)

if DEVICE.type == "cuda":
    torch.cuda.empty_cache()
print(f"Suportes completos: PARAM_LAYER={PARAM_LAYER} {tuple(X_T_SHARED_MAIN.shape)} | SEM={LAYER_MAIN} | PT_BRIDGE_LAYER={PT_BRIDGE_LAYER} (MRR_cal={_pt_mrr:.3f}) | {time.time()-t2:.1f}s")


# ============================================================================
# SECTION: 6. Métricas (fidelidade, semântica e posição/probabilidade)
# Source notebook cell: 15
# ============================================================================

# [Modelos: random, combined, param_wip, proc_focus_wip | Função: Define métricas de fidelidade ao professor (Recall@K, nDCG@K, Spearman), posição/probabilidade (Mean_Rank, Neighbor_Prob) e alinhamento externo GOLD no GPT-2]
def _dcg(gains, order, k):
    g = gains[order[:k]]
    return float((g / np.log2(np.arange(2, len(g) + 2))).sum())

def _spearman(a, b):
    ra, rb = rankdata(a), rankdata(b)
    return float(np.corrcoef(ra, rb)[0, 1]) if ra.std() > 0 and rb.std() > 0 else np.nan

def rank_metrics(score, rel, k):
    order = np.argsort(-score, kind="stable"); ideal = np.argsort(-rel, kind="stable")
    hit = len(set(order[:k].tolist()) & set(ideal[:k].tolist()))
    gains = rel - rel.min()
    idcg = _dcg(gains, ideal, k)
    inv_pos = np.empty_like(order)
    inv_pos[order] = np.arange(1, len(score) + 1)
    top_ideal = ideal[:k]
    mean_rank = float(inv_pos[top_ideal].mean())
    z_scaled = (score - score.max()) / 0.05
    probs = np.exp(z_scaled) / np.exp(z_scaled).sum()
    neighbor_prob = float(probs[top_ideal].sum())
    return {"Recall@K": hit / k, "nDCG@K": _dcg(gains, order, k) / idcg if idcg > 0 else np.nan,
            "Spearman": _spearman(score, rel), "Mean_Rank": mean_rank, "Neighbor_Prob": neighbor_prob}

def gold_metrics(score, gold, k):
    order = np.argsort(-score, kind="stable"); ideal = np.argsort(-gold, kind="stable")
    idcg = _dcg(gold, ideal, k)
    return {"P@K_gold": float((gold[order[:k]] > 0).mean()),
            "nDCG@K_gold": _dcg(gold, order, k) / idcg if idcg > 0 else np.nan,
            "Spearman_gold": _spearman(score, gold)}

M_TEACHER = ["Recall@K", "nDCG@K", "Spearman", "Mean_Rank", "Neighbor_Prob"]
M_GOLD = ["P@K_gold", "nDCG@K_gold", "Spearman_gold"]
ALL_METRICS = M_TEACHER + M_GOLD
METHOD_ORDER = ["random", "combined", "param_wip", "proc_focus_wip"]

def eval_block(scores, rel, gold, meta, teacher_metrics=True):
    rows, k = [], min(TOP_K, scores.shape[1])
    for i in range(scores.shape[0]):
        r = {**meta, "target": TARGETS[i]}
        if teacher_metrics:
            r.update(rank_metrics(scores[i], rel[i], k))
        r.update(gold_metrics(scores[i], gold[i], k))
        rows.append(r)
    return rows


# ============================================================================
# SECTION: 7. Treino: `random` vs. `combined` (Restrito) vs. `param_wip` (Método B) vs. `proc_focus_wip` (Método C-1)
# Source notebook cell: 17
# ============================================================================

# [Modelos: combined | Função: Padroniza escores por linha e calcula perdas por cosseno centralizado + ranking pareado no GPT-2]
def zscore(x):
    return (x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True) + 1e-6)

def per_target_losses(V, rel, A_tr, k=TOP_K, mu=None):
    mu_ref = MU if mu is None else mu
    pred = F.normalize(V - mu_ref, dim=1) @ A_tr.T                 # [T, M_a]
    if STANDARDIZE_RELATIONS:
        l_cos = ((zscore(pred) - zscore(rel)) ** 2).mean(1)
    else:
        l_cos = ((pred - rel) ** 2).mean(1)
    kk = min(k, rel.shape[1] - 1)
    top = rel.topk(kk, dim=1).indices
    pos = torch.zeros_like(rel, dtype=torch.bool).scatter_(1, top, True)
    pair = pos.unsqueeze(2) & (~pos).unsqueeze(1)
    diff = pred.unsqueeze(2) - pred.unsqueeze(1)
    l_rank = (F.softplus(RANK_MARGIN - diff) * pair).sum((1, 2)) / pair.sum((1, 2)).clamp(min=1)
    return l_cos, l_rank

# [Modelos: param_wip | Função: Otimiza matriz convexa P via InfoNCE simétrico, cobertura soft k-means, ortogonalidade e controle de norma sobre V_shared_train entre Qwen2.5 e GPT-2]
def learn_param_anchors_shared(X_T_w, X_S_w, m, seed, epochs=PARAM_EPOCHS, lr=PARAM_LR):
    """PARAM (Svendsen et al., ICANN 2026) escalável para K grande (ex: 7373), evitando colapso na origem via k-means++."""
    dev = X_S_w.device
    K_tr = X_S_w.shape[0]
    m = min(int(m), K_tr)
    init_idx = _kmeanspp_pick(X_S_w, m, seed=777 + int(seed))
    d2_init = torch.cdist(X_S_w[init_idx], X_S_w, p=2).pow(2)
    g_p = torch.Generator(device=dev).manual_seed(888 + int(seed) + K_tr)
    init_Z = -3.0 * (d2_init / d2_init.median().clamp(min=1e-4)) + 0.05 * torch.randn(m, K_tr, generator=g_p, device=dev)
    Z = nn.Parameter(init_Z)
    opt_p = torch.optim.Adam([Z], lr=lr)
    I_m = torch.eye(m, device=dev)
    target_len_T = (X_T_w.norm(dim=1).median() * 0.80).detach()
    target_len_S = (X_S_w.norm(dim=1).median() * 0.80).detach()
    B = min(K_tr, PARAM_BATCH_SIZE)
    labels_b = torch.arange(B, device=dev)

    for _ in range(epochs):
        opt_p.zero_grad()
        P = F.softmax(Z / PARAM_MIX_TEMP, dim=1)                  # [m, K_tr] linha-estocástica
        P_T = P @ X_T_w                                           # [m, H_T]
        P_S = P @ X_S_w                                           # [m, H_S]
        if B < K_tr:
            b_idx = torch.randperm(K_tr, generator=g_p, device=dev)[:B]
            X_T_b, X_S_b = X_T_w[b_idx], X_S_w[b_idx]
        else:
            X_T_b, X_S_b = X_T_w, X_S_w

        # 1. Cobertura soft k-means (L_cov)
        d_T = torch.cdist(X_T_b, P_T, p=2).pow(2)
        d_S = torch.cdist(X_S_b, P_S, p=2).pow(2)
        l_cov = 0.5 * ((-PARAM_COV_TEMP * torch.logsumexp(-d_T / PARAM_COV_TEMP, dim=1)).mean() +
                       (-PARAM_COV_TEMP * torch.logsumexp(-d_S / PARAM_COV_TEMP, dim=1)).mean())
        # 2. Ortogonalidade entre protótipos (L_orth)
        PTn, PSn = F.normalize(P_T, dim=1), F.normalize(P_S, dim=1)
        l_orth = 0.5 * ((PTn @ PTn.T - I_m).pow(2).mean() + (PSn @ PSn.T - I_m).pow(2).mean())
        # 3. Controle de norma (L_len)
        l_len = 0.5 * ((P_T.norm(dim=1) - target_len_T).pow(2).mean() +
                       (P_S.norm(dim=1) - target_len_S).pow(2).mean())
        # 4. InfoNCE Simétrico multi-espaço com temperatura afiada (τ_nce = 0.07)
        rr_T = F.normalize(X_T_b @ P_T.T, dim=1)
        rr_S = F.normalize(X_S_b @ P_S.T, dim=1)
        logits = (rr_T @ rr_S.T) / PARAM_NCE_TEMP
        l_sym = 0.5 * (F.cross_entropy(logits, labels_b) + F.cross_entropy(logits.T, labels_b))

        loss_p = LAMBDA_SYM_NCE * l_sym + LAMBDA_COV * l_cov + LAMBDA_ORTH * l_orth + LAMBDA_LEN * l_len
        loss_p.backward()
        opt_p.step()

    with torch.no_grad():
        return F.softmax(Z / PARAM_MIX_TEMP, dim=1).detach()

def _eval_ridge_cross_space(r_T_va, A_S_base, G_S_base, lam, w_S, X_S_va, XS_va_u, is_wip=True, mu_cos=None):
    I_m = torch.eye(G_S_base.shape[0], device=G_S_base.device)
    V_space = r_T_va @ torch.linalg.solve(G_S_base + lam * I_m, A_S_base)
    if is_wip:
        V_hat = unwhiten(V_space, w_S)
        mu_ref = w_S["mu"]
    else:
        V_hat = V_space + mu_cos
        mu_ref = mu_cos
    V_u = F.normalize(V_hat - mu_ref, dim=1)
    sim = V_u @ XS_va_u.T
    ranks = 1 + (sim > sim.diag().unsqueeze(1)).sum(dim=1)
    r1 = float((ranks == 1).float().mean().item())
    r5 = float((ranks <= 5).float().mean().item())
    mrr = float((1.0 / ranks.float()).mean().item())
    cos_m = float(sim.diag().mean().item())
    return r1, r5, mrr, cos_m, V_hat, V_u

# [Modelos: param_wip | Função: Constrói ponte WIP pareada via protótipos PARAM m=512 com calibração Dual-Ridge λ*, escala c_cal e norma γ_norm sem vazamento em V_shared_val]
def build_and_calibrate_param_bridge(X_T_all, X_S_all, tr_idx, va_idx, m, seed, epochs=PARAM_EPOCHS, verbose=False):
    """Constrói ponte simétrica pareada PARAM+WIP em V_shared_train e calibra (c_cal, λ*, γ_norm) sem vazamento em V_shared_val."""
    X_T_tr = X_T_all[tr_idx].to(DEVICE).float()
    X_S_tr = X_S_all[tr_idx].to(DEVICE).float()
    X_T_va = X_T_all[va_idx].to(DEVICE).float()
    X_S_va = X_S_all[va_idx].to(DEVICE).float()

    w_T = fit_whitener(X_T_tr, shrinkage=WIP_SHRINKAGE_PARAM)
    w_S = fit_whitener(X_S_tr, shrinkage=WIP_SHRINKAGE_PARAM)
    X_T_tr_w = apply_whitener(X_T_tr, w_T)
    X_S_tr_w = apply_whitener(X_S_tr, w_S)
    X_T_va_w = apply_whitener(X_T_va, w_T)

    P_mat = learn_param_anchors_shared(X_T_tr_w, X_S_tr_w, m=m, seed=seed, epochs=epochs)
    with torch.no_grad():
        A_T_w = (P_mat @ X_T_tr_w).detach()
        A_S_w = (P_mat @ X_S_tr_w).detach()

        K_tr = X_T_tr_w.shape[0]
        g_sc = torch.Generator(device=DEVICE).manual_seed(99 + int(seed))
        cal_idx = torch.randperm(K_tr, generator=g_sc, device=DEVICE)[:min(K_tr, 2048)]
        R_T_cal = X_T_tr_w[cal_idx] @ A_T_w.T
        R_S_cal = X_S_tr_w[cal_idx] @ A_S_w.T
        c_cal = float(((R_S_cal * R_T_cal).sum() / R_T_cal.pow(2).sum().clamp(min=1e-8)).item())

        r_T_va = c_cal * (X_T_va_w @ A_T_w.T)
        G_S = A_S_w @ A_S_w.T
        XS_va_u = F.normalize(X_S_va - w_S["mu"], dim=1)
        best_obj, best_tuple = -1e9, None
        for lam in PARAM_RIDGE_GRID:
            r1, r5, mrr, cos_m, V_hat, V_u = _eval_ridge_cross_space(r_T_va, A_S_w, G_S, lam, w_S, X_S_va, XS_va_u, is_wip=True)
            score = mrr + 0.25 * cos_m
            if score > best_obj:
                best_obj = score
                best_tuple = (lam, r1, r5, mrr, cos_m, V_hat, V_u)

        lam_star, pw_r1, pw_r5, pw_mrr, pw_cos, V_va_best, V_va_u = best_tuple
        true_norms = (X_S_va - w_S["mu"]).norm(dim=1)
        pred_norms = (V_va_best - w_S["mu"]).norm(dim=1)
        gamma_norm = float(torch.clamp(true_norms.median() / pred_norms.median().clamp(min=1e-6), 0.5, 2.5).item())
        V_va_scaled = w_S["mu"] + gamma_norm * (V_va_best - w_S["mu"])
        norm_ratio = float(((V_va_scaled - w_S["mu"]).norm(dim=1).median() / true_norms.median().clamp(min=1e-6)).item())

        val_metrics = {
            "PARAM+WIP_R@1": pw_r1, "PARAM+WIP_R@5": pw_r5, "PARAM+WIP_MRR": pw_mrr,
            "PARAM+WIP_Cos": pw_cos, "c_cal": c_cal, "lam_star": lam_star,
            "gamma_norm": gamma_norm, "norm_ratio": norm_ratio,
        }

        if verbose:
            W_voc_u = F.normalize(W0[:ORIG_VOCAB].float().to(DEVICE) - w_S["mu"], dim=1)
            true_ids_va = torch.tensor([SHARED_S_IDS[i] for i in va_idx], dtype=torch.long, device=DEVICE)

            def _vocab_med_rank(V_u_pred):
                sim_full = V_u_pred @ W_voc_u.T
                true_s = sim_full.gather(1, true_ids_va.unsqueeze(1))
                return float((1 + (sim_full > true_s).sum(dim=1)).float().median().item())

            pw_vrank = _vocab_med_rank(V_va_u)
            val_metrics["PARAM+WIP_MedRankVocab"] = pw_vrank

            g_rnd = torch.Generator(device=DEVICE).manual_seed(555 + int(seed))
            rnd_idx = torch.randperm(K_tr, generator=g_rnd, device=DEVICE)[:m]
            AT_rw, AS_rw = X_T_tr_w[rnd_idx], X_S_tr_w[rnd_idx]
            c_rw = float((((X_S_tr_w[cal_idx] @ AS_rw.T) * (X_T_tr_w[cal_idx] @ AT_rw.T)).sum() /
                          (X_T_tr_w[cal_idx] @ AT_rw.T).pow(2).sum().clamp(min=1e-8)).item())
            rw_best = max(
                (_eval_ridge_cross_space(c_rw * (X_T_va_w @ AT_rw.T), AS_rw, AS_rw @ AS_rw.T, l, w_S, X_S_va, XS_va_u, is_wip=True)
                 for l in PARAM_RIDGE_GRID), key=lambda t: t[2]
            )
            mu_T_c = (X_T_tr.mean(0, keepdim=True) if CENTER_SPACES else torch.zeros(1, X_T_tr.shape[1], device=DEVICE)).detach()
            mu_S_c = (X_S_tr.mean(0, keepdim=True) if CENTER_SPACES else torch.zeros(1, X_S_tr.shape[1], device=DEVICE)).detach()
            XT_c_tr = F.normalize(X_T_tr - mu_T_c, dim=1)
            XS_c_tr = F.normalize(X_S_tr - mu_S_c, dim=1)
            AT_rc, AS_rc = XT_c_tr[rnd_idx], XS_c_tr[rnd_idx]
            XT_c_va = F.normalize(X_T_va - mu_T_c, dim=1)
            c_rc = float((((XS_c_tr[cal_idx] @ AS_rc.T) * (XT_c_tr[cal_idx] @ AT_rc.T)).sum() /
                          (XT_c_tr[cal_idx] @ AT_rc.T).pow(2).sum().clamp(min=1e-8)).item())
            rc_best = max(
                (_eval_ridge_cross_space(c_rc * (XT_c_va @ AT_rc.T), AS_rc, AS_rc @ AS_rc.T, l, w_S, X_S_va, XS_va_u, is_wip=False, mu_cos=mu_S_c)
                 for l in PARAM_RIDGE_GRID), key=lambda t: t[2]
            )
            diag_df = pd.DataFrame([
                {"Ponte Cross-Space (V_shared_val)": "Random + Cosine", "R@1": rc_best[0], "R@5": rc_best[1], "MRR": rc_best[2],
                 "Cos_True": rc_best[3], "MedRank_Vocab50k": _vocab_med_rank(rc_best[5])},
                {"Ponte Cross-Space (V_shared_val)": "Random + WIP",    "R@1": rw_best[0], "R@5": rw_best[1], "MRR": rw_best[2],
                 "Cos_True": rw_best[3], "MedRank_Vocab50k": _vocab_med_rank(rw_best[5])},
                {"Ponte Cross-Space (V_shared_val)": "PARAM + WIP",     "R@1": pw_r1,      "R@5": pw_r5,      "MRR": pw_mrr,
                 "Cos_True": pw_cos,     "MedRank_Vocab50k": pw_vrank},
            ]).round(4)
            print(f"\n[Diagnóstico param_wip V_shared_val | n_val={len(va_idx)}, m={m}, λ*={lam_star}, γ_norm={gamma_norm:.3f}, norm_ratio={norm_ratio:.3f}]")
            display(diag_df)

        return {
            "w_T": w_T, "w_S": w_S, "P_mat": P_mat, "A_T_w": A_T_w, "A_S_w": A_S_w,
            "c_cal": c_cal, "lam_star": lam_star, "gamma_norm": gamma_norm,
            "G_S": G_S.detach(), "val_metrics": val_metrics,
        }

_PARAM_BRIDGE_CACHE = {}
_PARAM_BRIDGE_ORDER = []
def get_shared_bridge(layer, split_seed, param_seed, verbose=False, use_scan=False):
    ck = (int(layer), int(split_seed), int(param_seed), bool(use_scan))
    if ck not in _PARAM_BRIDGE_CACHE:
        use_full = (not use_scan) and (int(layer) == PARAM_LAYER)
        if use_full:
            tr_s, va_s = split_shared_indices(split_seed)
            X_T_src = X_T_SHARED_MAIN
            src_S = E_SHARED_S
            m_b, ep_b = PARAM_NUM_PROTOS_EFF, PARAM_EPOCHS
        else:
            li = LAYERS.index(int(layer))
            X_T_src = SIG_SHARED_SCAN[:, li].float()
            src_S = E_SHARED_S[SCAN_SUB_IDX]
            n_l = X_T_src.shape[0]
            rs_l = np.random.RandomState(7000 + int(split_seed))
            p_l = rs_l.permutation(n_l)
            n_vl = max(24, int(round(0.15 * n_l)))
            tr_s, va_s = np.sort(p_l[n_vl:]), np.sort(p_l[:n_vl])
            m_b, ep_b = min(192, len(tr_s) // 2), 50
        _PARAM_BRIDGE_CACHE[ck] = build_and_calibrate_param_bridge(
            X_T_src, src_S, tr_s, va_s, m=m_b, seed=param_seed, epochs=ep_b, verbose=verbose
        )
        _PARAM_BRIDGE_ORDER.append(ck)
        if len(_PARAM_BRIDGE_ORDER) > 12:
            old_ck = _PARAM_BRIDGE_ORDER.pop(0)
            _PARAM_BRIDGE_CACHE.pop(old_ck, None)
    return _PARAM_BRIDGE_CACHE[ck]

# [Modelos: param_wip | Função: Inicializa vetores via Dual-Ridge WIP analítico, refina com Adam puro em espaço WIP-PARAM (sem E_INIT) e retorna ao GPT-2 via unwhiten com norma livre calibrada γ_norm]
def fit_param_wip_unrestricted(X_T_targets, bridge, noise_seed=None, epochs=PARAM_TARGET_EPOCHS):
    """Inicialização Dual-Ridge WIP + refinamento Adam puro + unwhiten com norma livre calibrada."""
    T_w = apply_whitener(X_T_targets.to(DEVICE).float(), bridge["w_T"])
    r_T = (bridge["c_cal"] * (T_w @ bridge["A_T_w"].T)).detach()     # [N_T, m]
    m_b = bridge["G_S"].shape[0]
    I_m = torch.eye(m_b, device=DEVICE)
    V_w_init = torch.linalg.solve(bridge["G_S"] + bridge["lam_star"] * I_m, bridge["A_S_w"])
    V_w_init = (r_T @ V_w_init).detach()

    if noise_seed is not None and INIT_NOISE > 0:
        g_n = torch.Generator(device=DEVICE).manual_seed(3500 + int(noise_seed))
        rms_w = V_w_init.norm(dim=1, keepdim=True) / math.sqrt(HS)
        V_w_init = V_w_init + (0.20 * INIT_NOISE) * rms_w * torch.randn(V_w_init.shape, generator=g_n, device=DEVICE)

    V_w = nn.Parameter(V_w_init.clone())
    opt_w = torch.optim.Adam([V_w], lr=PARAM_TARGET_LR)
    A_S_w = bridge["A_S_w"]
    r_var = r_T.var(dim=1, keepdim=True).clamp(min=1e-4).detach()
    lam_eff = (bridge["lam_star"] / (m_b * r_var.squeeze(1))).detach()

    for _ in range(epochs):
        opt_w.zero_grad()
        pred_r = V_w @ A_S_w.T
        l_wip_mse = ((pred_r - r_T).pow(2) / r_var).mean(1)
        l_rr_cos = 1.0 - F.cosine_similarity(pred_r, r_T, dim=1)
        l_ridge = lam_eff * V_w.pow(2).sum(1)
        loss = (l_wip_mse + PARAM_COS_WEIGHT * l_rr_cos + l_ridge).sum()
        loss.backward()
        opt_w.step()

    with torch.no_grad():
        V_raw = unwhiten(V_w.detach(), bridge["w_S"])
        return (bridge["w_S"]["mu"] + bridge["gamma_norm"] * (V_raw - bridge["w_S"]["mu"])).detach()

# [Modelos: combined | Função: Otimiza vetores no GPT-2 sobre âncoras científicas de treino em LAYER_MAIN usando cosseno centralizado + ranking pareado]
def fit_vectors(init, rel_tr, tr_idx, objective="combined"):
    """Otimização do Regime Restrito (combined)."""
    V = nn.Parameter(init.clone())
    opt = torch.optim.Adam([V], lr=LR)
    A_tr = A_C[torch.as_tensor(tr_idx, device=DEVICE)]
    rel = rel_tr.to(DEVICE).float()
    for _ in range(cfg.epochs):
        opt.zero_grad()
        lc, lr_ = per_target_losses(V, rel, A_tr)
        loss = (lc + LAMBDA_RANK * lr_).sum()
        loss.backward()
        opt.step()
    return V.detach()

# [Modelos: proc_focus_wip | Função: Ajusta ponte linear analítica de posto completo (SVD Ortogonal / Primal-Woodbury Ridge) e reconstrução esparsa FOCUS Sparsemax multi-camada com norm-matching local]
def _fit_procrustes_or_ridge_wip(X_T_tr_w, X_S_tr_w, lam, sample_weights=None):
    """Calcula mapa linear W [d_T, d_S] no espaço WIP: SVD Ortogonal (lam=0) ou Primal/Woodbury Ridge (lam>0)."""
    Xt = X_T_tr_w.float()
    Xs = X_S_tr_w.float()
    if sample_weights is not None:
        sw = sample_weights.to(Xt.device).float().clamp(min=1e-6).sqrt().unsqueeze(1)
        Xt = Xt * sw
        Xs = Xs * sw
    N, d_T = Xt.shape
    if float(lam) <= 0.0:
        U, _, Vt = torch.linalg.svd(Xt.T @ Xs, full_matrices=False)
        return (U @ Vt).detach()
    if N >= d_T:
        I_d = torch.eye(d_T, device=Xt.device, dtype=Xt.dtype)
        return torch.linalg.solve(Xt.T @ Xt + float(lam) * I_d, Xt.T @ Xs).detach()
    I_n = torch.eye(N, device=Xt.device, dtype=Xt.dtype)
    return (Xt.T @ torch.linalg.solve(Xt @ Xt.T + float(lam) * I_n, Xs)).detach()

def _focus_reconstruct(sim_mat, E_S_tr, mu_S, tau):
    """Aplica Sparsemax sobre similaridades, reconstrói no casco convexo de E_S_tr e calibra raio nativo local."""
    W_sp = sparsemax(sim_mat / float(tau), dim=1)
    bad = (W_sp.sum(dim=1) < 1e-8)
    if bad.any():
        W_sp = W_sp.clone()
        W_sp[bad] = F.softmax(sim_mat[bad] / max(float(tau), 1e-4), dim=1)
    V_raw = W_sp @ E_S_tr.float()
    V_matched = match_local_norm(V_raw, W_sp, E_S_tr, mu_S)
    return V_matched, W_sp

def _scale_to_median_norm(V_hat, mu_ref, target_norm, eps=1e-6):
    Vc = V_hat.float() - mu_ref.float()
    return mu_ref.float() + float(target_norm) * (Vc / Vc.norm(dim=1, keepdim=True).clamp(min=eps))

def _eval_pred_val(V_hat, mu_ref, XS_va_u):
    V_u = F.normalize(V_hat - mu_ref, dim=1)
    sim = V_u @ XS_va_u.T
    ranks = 1 + (sim > sim.diag().unsqueeze(1)).sum(dim=1)
    r1 = float((ranks == 1).float().mean().item())
    r5 = float((ranks <= 5).float().mean().item())
    mrr = float((1.0 / ranks.float()).mean().item())
    cos_m = float(sim.diag().mean().item())
    return r1, r5, mrr, cos_m, V_u

def build_and_calibrate_c_bridges(X_T_all, X_S_all, tr_idx, va_idx, seed=0, X_T_sem_all=None, verbose=False, param_ref_metrics=None):
    """Constrói e calibra em V_shared_val a ponte analítica 100% livre de PARAM de proc_focus_wip."""
    X_T_tr = X_T_all[tr_idx].to(DEVICE).float()
    X_S_tr = X_S_all[tr_idx].to(DEVICE).float()
    X_T_va = X_T_all[va_idx].to(DEVICE).float()
    X_S_va = X_S_all[va_idx].to(DEVICE).float()

    w_T = fit_whitener(X_T_tr, shrinkage=WIP_SHRINKAGE_PARAM)
    w_S = fit_whitener(X_S_tr, shrinkage=WIP_SHRINKAGE_PARAM)
    X_T_tr_w = apply_whitener(X_T_tr, w_T)
    X_S_tr_w = apply_whitener(X_S_tr, w_S)
    X_T_va_w = apply_whitener(X_T_va, w_T)

    true_med_norm = float((X_S_tr - w_S["mu"]).norm(dim=1).median().item())
    XS_va_u = F.normalize(X_S_va - w_S["mu"], dim=1)

    has_sem = (X_T_sem_all is not None)
    if has_sem:
        X_T_sem_tr = X_T_sem_all[tr_idx].to(DEVICE).float()
        X_T_sem_va = X_T_sem_all[va_idx].to(DEVICE).float()
        w_T_sem = fit_whitener(X_T_sem_tr, shrinkage=WIP_SHRINKAGE_PARAM)
        X_T_sem_tr_wn = F.normalize(apply_whitener(X_T_sem_tr, w_T_sem), dim=1)
        X_T_sem_va_wn = F.normalize(apply_whitener(X_T_sem_va, w_T_sem), dim=1)
        S_sem_va = X_T_sem_va_wn @ X_T_sem_tr_wn.T
    else:
        w_T_sem, X_T_sem_tr_wn, S_sem_va = None, None, None

    with torch.no_grad():
        # A) Componente linear de posto completo (Procrustes/Ridge WIP)
        best_proc = (-1e9, None)
        for lam in PROCRUSTES_RIDGE_GRID:
            W_cand = _fit_procrustes_or_ridge_wip(X_T_tr_w, X_S_tr_w, lam)
            V_cand = _scale_to_median_norm(unwhiten(X_T_va_w @ W_cand, w_S), w_S["mu"], true_med_norm)
            r1, r5, mrr, cos_m, V_u = _eval_pred_val(V_cand, w_S["mu"], XS_va_u)
            sc = mrr + 0.25 * cos_m
            if sc > best_proc[0]:
                best_proc = (sc, (lam, W_cand, V_cand))
        lam_proc_star, W_proc, V_va_proc = best_proc[1]

        # B) Temperatura base de Sparsemax em camada única (usada quando has_sem=False no Exp. 4)
        X_T_tr_wn = F.normalize(X_T_tr_w, dim=1)
        S_lex_va = F.normalize(X_T_va_w, dim=1) @ X_T_tr_wn.T
        best_foc = (-1e9, None)
        for tau in FOCUS_TAU_GRID:
            V_cand, W_sp = _focus_reconstruct(S_lex_va, X_S_tr, w_S["mu"], tau)
            nnz_mean = float((W_sp > 0).sum(dim=1).float().mean().item())
            r1, r5, mrr, cos_m, _ = _eval_pred_val(V_cand, w_S["mu"], XS_va_u)
            pen = 0.02 if (nnz_mean < 2.0 or nnz_mean > 150.0) else 0.0
            sc = mrr + 0.25 * cos_m - pen
            if sc > best_foc[0]:
                best_foc = (sc, (tau, V_cand, W_sp))
        tau_focus_star, V_va_foc, W_sp_foc = best_foc[1]

        # C) proc_focus_wip: fusão multi-camada + η* calibrado + norm-matching local
        if has_sem:
            best_mf = (-1e9, None)
            for beta_s in MULTILAYER_BETA_GRID:
                S_m_va = (1.0 - beta_s) * S_lex_va + beta_s * S_sem_va
                for tau in FOCUS_TAU_GRID:
                    V_cand, W_sp = _focus_reconstruct(S_m_va, X_S_tr, w_S["mu"], tau)
                    r1, r5, mrr, cos_m, _ = _eval_pred_val(V_cand, w_S["mu"], XS_va_u)
                    sc = mrr + 0.25 * cos_m
                    if sc > best_mf[0]:
                        best_mf = (sc, (beta_s, tau, V_cand, W_sp))
            beta_sem_star, tau_multi_star, V_va_foc_m, W_sp_m = best_mf[1]
        else:
            beta_sem_star, tau_multi_star, V_va_foc_m, W_sp_m = 0.0, tau_focus_star, V_va_foc, W_sp_foc

        best_pf = (-1e9, None)
        for eta in FOCUS_ETA_GRID:
            V_mix = match_local_norm((1.0 - eta) * V_va_foc_m + eta * V_va_proc, W_sp_m, X_S_tr, w_S["mu"])
            r1, r5, mrr, cos_m, V_u = _eval_pred_val(V_mix, w_S["mu"], XS_va_u)
            sc = mrr + 0.25 * cos_m
            if sc > best_pf[0]:
                best_pf = (sc, (eta, r1, r5, mrr, cos_m, V_mix, V_u))
        eta_star, pf_r1, pf_r5, pf_mrr, pf_cos, V_va_pf, V_va_pf_u = best_pf[1]

        val_metrics = {
            "ProcFocus_R@1": pf_r1, "ProcFocus_R@5": pf_r5, "ProcFocus_MRR": pf_mrr, "ProcFocus_Cos": pf_cos,
            "lam_proc_star": lam_proc_star, "tau_focus_star": tau_focus_star,
            "beta_sem_star": beta_sem_star, "tau_multi_star": tau_multi_star,
            "eta_star": eta_star, "true_med_norm": true_med_norm,
        }

        if verbose:
            W_voc_u = F.normalize(W0[:ORIG_VOCAB].float().to(DEVICE) - w_S["mu"], dim=1)
            true_ids_va = torch.tensor([SHARED_S_IDS[i] for i in va_idx], dtype=torch.long, device=DEVICE)

            def _vocab_rank(V_u_pred):
                sim_full = V_u_pred @ W_voc_u.T
                true_s = sim_full.gather(1, true_ids_va.unsqueeze(1))
                return float((1 + (sim_full > true_s).sum(dim=1)).float().median().item())

            def _norm_med(V_pred):
                return float((V_pred - w_S["mu"]).norm(dim=1).median().item())

            pf_vr = _vocab_rank(V_va_pf_u)
            val_metrics["ProcFocus_MedRankVocab"] = pf_vr
            rows_diag = []
            if param_ref_metrics is not None:
                rows_diag.append({
                    "Ponte Cross-Space (V_shared_val)": "PARAM(512) + WIP [param_wip]",
                    "R@1": param_ref_metrics["PARAM+WIP_R@1"], "R@5": param_ref_metrics["PARAM+WIP_R@5"],
                    "MRR": param_ref_metrics["PARAM+WIP_MRR"], "Cos_True": param_ref_metrics["PARAM+WIP_Cos"],
                    "MedRank_Vocab50k": param_ref_metrics.get("PARAM+WIP_MedRankVocab", float("nan")),
                    "Norm_Med": round(true_med_norm * param_ref_metrics["norm_ratio"], 4),
                })
            rows_diag.append({
                "Ponte Cross-Space (V_shared_val)": "Proc + FOCUS + WIP [proc_focus_wip]",
                "R@1": pf_r1, "R@5": pf_r5, "MRR": pf_mrr, "Cos_True": pf_cos,
                "MedRank_Vocab50k": pf_vr, "Norm_Med": _norm_med(V_va_pf),
            })
            print(f"\n[Diagnóstico proc_focus_wip V_shared_val | n_val={len(va_idx)}, λ_proc={lam_proc_star}, τ_multi={tau_multi_star}, β_sem={beta_sem_star:.2f}, η*={eta_star:.2f}, norm_nat={true_med_norm:.3f}]")
            display(pd.DataFrame(rows_diag).round(4))

        return {
            "w_T": w_T, "w_S": w_S, "E_S_tr": X_S_tr, "X_T_tr_wn": X_T_tr_wn,
            "w_T_sem": w_T_sem, "X_T_sem_tr_wn": X_T_sem_tr_wn,
            "true_med_norm": true_med_norm,
            "W_proc": W_proc, "tau_focus_star": tau_focus_star,
            "beta_sem_star": beta_sem_star, "tau_multi_star": tau_multi_star,
            "eta_star": eta_star, "val_metrics": val_metrics,
        }

_C_BRIDGE_CACHE = {}
_C_BRIDGE_ORDER = []
def get_c_bridge(layer, split_seed, verbose=False, use_scan=False, param_ref_metrics=None, X_T_override=None, X_T_sem_override=None):
    is_custom = (X_T_override is not None)
    ck = (int(layer), int(split_seed), bool(use_scan), is_custom)
    if ck not in _C_BRIDGE_CACHE:
        use_full = (not use_scan) and ((int(layer) == int(PARAM_LAYER)) or is_custom)
        if use_full:
            tr_s, va_s = split_shared_indices(split_seed)
            X_T_src = X_T_override if is_custom else X_T_SHARED_MAIN
            X_T_sem_src = X_T_sem_override if is_custom else X_T_SHARED_SEM
            src_S = E_SHARED_S
        else:
            li = LAYERS.index(int(layer))
            X_T_src = SIG_SHARED_SCAN[:, li].float()
            X_T_sem_src = None
            src_S = E_SHARED_S[SCAN_SUB_IDX]
            n_l = X_T_src.shape[0]
            rs_l = np.random.RandomState(7000 + int(split_seed))
            p_l = rs_l.permutation(n_l)
            n_vl = max(24, int(round(0.15 * n_l)))
            tr_s, va_s = np.sort(p_l[n_vl:]), np.sort(p_l[:n_vl])
        _C_BRIDGE_CACHE[ck] = build_and_calibrate_c_bridges(
            X_T_src, src_S, tr_s, va_s, seed=split_seed, X_T_sem_all=X_T_sem_src,
            verbose=verbose, param_ref_metrics=param_ref_metrics
        )
        _C_BRIDGE_ORDER.append(ck)
        if len(_C_BRIDGE_ORDER) > 8:
            old_ck = _C_BRIDGE_ORDER.pop(0)
            _C_BRIDGE_CACHE.pop(old_ck, None)
    return _C_BRIDGE_CACHE[ck]

@torch.no_grad()
def _compute_target_focus_sims(X_T_targets, c_bridge, X_T_targets_sem=None, already_whitened=False):
    T_w = X_T_targets.to(DEVICE).float() if already_whitened else apply_whitener(X_T_targets.to(DEVICE).float(), c_bridge["w_T"])
    S_lex = F.normalize(T_w, dim=1) @ c_bridge["X_T_tr_wn"].T
    if X_T_targets_sem is not None and c_bridge["w_T_sem"] is not None:
        T_sem_w = F.normalize(apply_whitener(X_T_targets_sem.to(DEVICE).float(), c_bridge["w_T_sem"]), dim=1)
        S_sem = T_sem_w @ c_bridge["X_T_sem_tr_wn"].T
        beta = c_bridge["beta_sem_star"]
        S_multi = (1.0 - beta) * S_lex + beta * S_sem
    else:
        S_multi = S_lex
    return T_w, S_lex, S_multi

@torch.no_grad()
def fit_proc_focus_wip(X_T_targets, c_bridge, X_T_targets_sem=None, already_whitened=False):
    """Método C-1 (Sem PARAM): fusão calibrada Procrustes-WIP + FOCUS Sparsemax + multi-camada com norm-matching local."""
    T_w, _, S_multi = _compute_target_focus_sims(X_T_targets, c_bridge, X_T_targets_sem=X_T_targets_sem, already_whitened=already_whitened)
    V_proc = _scale_to_median_norm(unwhiten(T_w @ c_bridge["W_proc"], c_bridge["w_S"]), c_bridge["w_S"]["mu"], c_bridge["true_med_norm"])
    tau = c_bridge["tau_multi_star"] if (X_T_targets_sem is not None and c_bridge["w_T_sem"] is not None) else c_bridge["tau_focus_star"]
    V_foc, W_sp = _focus_reconstruct(S_multi, c_bridge["E_S_tr"], c_bridge["w_S"]["mu"], tau)
    eta = c_bridge["eta_star"]
    return match_local_norm((1.0 - eta) * V_foc + eta * V_proc, W_sp, c_bridge["E_S_tr"], c_bridge["w_S"]["mu"]).detach()

# Executa calibração e exibe diagnóstico cross-space em V_shared_val para seed 0 antes dos experimentos
PRIMARY_BRIDGE = get_shared_bridge(PARAM_LAYER, split_seed=0, param_seed=0, verbose=True)
PRIMARY_C_BRIDGE = get_c_bridge(PARAM_LAYER, split_seed=0, verbose=True, param_ref_metrics=PRIMARY_BRIDGE["val_metrics"])

VECTORS, TOPK = {}, {}
_TARGET_VEC_CACHE = {}   # evita recomputar métodos de V_shared nos 4 valores de frac (independência de frac)
SHARED_SPACE_METHODS = ("param_wip", "proc_focus_wip")
FREE_NORM_METHODS = {"param_wip", "proc_focus_wip"}

# [Modelos: random, combined, param_wip, proc_focus_wip | Função: Executa uma repetição completa comparando os 4 modelos em V_shared e âncoras científicas, avaliando via student_scores e preservando norma livre/nativa em param_wip e proc_focus_wip]
def run_trial(seed, frac, layer, objectives, split_seed=None, tag="all_vary", keep=False, param_layer=None):
    """Executa uma repetição combinando random, combined (em `layer`), param_wip e proc_focus_wip (em `param_layer`)."""
    split_seed = seed if split_seed is None else split_seed
    p_layer = PARAM_LAYER if param_layer is None else param_layer
    rs = np.random.RandomState(1000 + split_seed)
    perm = rs.permutation(N_A)
    n_tr = int(min(max(round(frac * N_A), TOP_K + 2), N_A - TOP_K))
    tr, te = np.sort(perm[:n_tr]), np.sort(perm[n_tr:])
    rt = np.random.RandomState(2000 + seed)
    tmpl_idx = tuple(sorted(rt.choice(len(TRAIN_TEMPLATE_POOL), size=cfg.n_train_templates, replace=False).tolist()))

    rel_all = teacher_rel(SIG_TRAIN, "train", tmpl_idx, layer)
    rel_held = teacher_rel(SIG_HELD, "held", tuple(range(len(HELDOUT_TEMPLATES))), layer)

    g = torch.Generator().manual_seed(3000 + seed)
    noise = torch.randn(E_INIT.shape, generator=g).to(DEVICE)
    rms = (E_INIT - MU).norm(dim=1, keepdim=True) / math.sqrt(HS)
    init = E_INIT + INIT_NOISE * rms * noise

    g_rand = torch.Generator().manual_seed(5000 + seed)
    rand_dir = F.normalize(torch.randn(E_INIT.shape, generator=g_rand).to(DEVICE), dim=1)
    E_RAND = MU + C_REF.unsqueeze(1) * rand_dir
    methods = {"random": E_RAND}
    rel_tr = rel_all[:, tr]

    # [Modelos: combined | Função: Otimiza método restrito sobre âncoras científicas na camada `layer` do Qwen2.5]
    if "combined" in objectives:
        methods["combined"] = fit_vectors(init, rel_tr, tr, "combined")

    # [Modelos: param_wip, proc_focus_wip | Função: Calcula e armazena em cache (por seed/camada, independente de `frac`) os vetores dos métodos em V_shared]
    need_b = "param_wip" in objectives
    need_c = "proc_focus_wip" in objectives
    if need_b or need_c:
        is_layer_sweep = (tag == "layers")
        s_split = 0 if tag == "split_fixed" else split_seed
        ck_tv = (tag, int(seed), int(s_split), int(p_layer), is_layer_sweep, tuple(o for o in SHARED_SPACE_METHODS if o in objectives))
        if ck_tv not in _TARGET_VEC_CACHE:
            use_full_t = (not is_layer_sweep) and (int(p_layer) == int(PARAM_LAYER))
            X_T_tgt = X_T_TARGETS_PARAM if use_full_t else X_T_TARGETS_SCAN[:, LAYERS.index(int(p_layer))].float()
            X_T_tgt_sem = None if is_layer_sweep else X_T_TARGETS_SEM
            res_p = {}
            if need_b:
                bridge = get_shared_bridge(p_layer, split_seed=s_split, param_seed=seed, verbose=False, use_scan=is_layer_sweep)
                res_p["param_wip"] = fit_param_wip_unrestricted(X_T_tgt, bridge, noise_seed=seed)
            if need_c:
                c_bridge = get_c_bridge(p_layer, split_seed=s_split, verbose=False, use_scan=is_layer_sweep)
                res_p["proc_focus_wip"] = fit_proc_focus_wip(X_T_tgt, c_bridge, X_T_targets_sem=X_T_tgt_sem)
            _TARGET_VEC_CACHE[ck_tv] = res_p
        for o in SHARED_SPACE_METHODS:
            if o in objectives:
                methods[o] = _TARGET_VEC_CACHE[ck_tv][o]

    rows = []
    for name, V in methods.items():
        eff_l = p_layer if name in SHARED_SPACE_METHODS else layer
        meta = dict(seed=seed, mode=tag, frac=frac, layer=layer, eff_layer=eff_l, method=name)
        sc_tr = student_scores(V, tr).cpu().numpy()
        sc_te = student_scores(V, te).cpu().numpy()
        rows += eval_block(sc_tr, rel_all[:, tr].numpy(), GOLD[:, tr], {**meta, "split": "train"})
        rows += eval_block(sc_te, rel_all[:, te].numpy(), GOLD[:, te], {**meta, "split": "test"})
        rows += eval_block(sc_te, rel_held[:, te].numpy(), GOLD[:, te], {**meta, "split": "test_newctx"})
        if keep:
            kk = min(TOP_K, len(te))
            TOPK[(tag, seed, name)] = te[np.argsort(-sc_te, axis=1, kind="stable")[:, :kk]]
    if keep:
        # [Modelos: random, combined (norma fixa C_REF via finalize) | param_wip, proc_focus_wip (norma livre/nativa)]
        VECTORS[(tag, seed)] = {
            n: (V.detach().cpu() if n in FREE_NORM_METHODS else finalize(V).cpu())
            for n, V in methods.items()
        }
    return rows


# ============================================================================
# SECTION: 8. Estatística: bootstrap em dois níveis e comparações pareadas
# Source notebook cell: 19
# ============================================================================

# [Modelos: random, combined, param_wip, proc_focus_wip | Função: Implementa bootstrap em dois níveis (seeds × alvos), sumarização com IC95% e deltas pareados entre modelos]
def cluster_bootstrap(M, n_boot=N_BOOT, seed=0):
    M = np.asarray(M, float)
    S, T = M.shape
    rng = np.random.RandomState(seed)
    stats = np.empty(n_boot)
    for b in range(n_boot):
        stats[b] = np.nanmean(M[np.ix_(rng.randint(0, S, S), rng.randint(0, T, T))])
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return float(np.nanmean(M)), float(lo), float(hi)

def _mat(sub, m):
    return sub.pivot_table(index="seed", columns="target", values=m, aggfunc="mean")

def summarize(df, keys, metrics):
    rows = []
    for gk, sub in df.groupby(keys, sort=False):
        gk = gk if isinstance(gk, tuple) else (gk,)
        for m in metrics:
            M = _mat(sub, m)
            if M.size == 0 or M.isna().all().all():
                continue
            mean, lo, hi = cluster_bootstrap(M.values)
            sm = np.nanmean(M.values, axis=1)
            rows.append({**dict(zip(keys, gk)), "metric": m, "mean": mean, "lo": lo, "hi": hi,
                         "std_seeds": float(sm.std(ddof=1)) if len(sm) > 1 else np.nan, "n_seeds": M.shape[0]})
    return pd.DataFrame(rows)

def paired_delta(df, keys, col, a, b, metrics):
    """Δ = (col==a) − (col==b), pareado por seed×alvo, dentro de cada grupo de `keys`."""
    rows = []
    for gk, sub in df.groupby(keys, sort=False):
        gk = gk if isinstance(gk, tuple) else (gk,)
        for m in metrics:
            Ma, Mb = _mat(sub[sub[col] == a], m), _mat(sub[sub[col] == b], m)
            if Ma.empty or Mb.empty:
                continue
            ri, ci = Ma.index.intersection(Mb.index), Ma.columns.intersection(Mb.columns)
            D = Ma.loc[ri, ci].values - Mb.loc[ri, ci].values
            if np.isnan(D).all():
                continue
            mean, lo, hi = cluster_bootstrap(D)
            rows.append({**dict(zip(keys, gk)), "metric": m, "comparação": f"{a} − {b}", "Δ": mean, "lo": lo, "hi": hi,
                         "significativo": bool(lo > 0 or hi < 0)})
    return pd.DataFrame(rows)

def fmt(summ, index, columns="metric"):
    s = summ.copy()
    s["txt"] = s.apply(lambda r: f"{r['mean']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}]", axis=1)
    return s.pivot_table(index=index, columns=columns, values="txt", aggfunc="first")

def ordered(df, col="method"):
    present = [m for m in METHOD_ORDER if m in set(df[col])]
    return df.set_index(col).loc[present].reset_index()


# ============================================================================
# SECTION: 9. Execução das repetições (Exp. 1, 2 e 3a)
# Source notebook cell: 21
# ============================================================================

# [Modelos: random, combined, param_wip, proc_focus_wip | Função: Executa todas as seeds e frações (all_vary e split_fixed), gerando os resultados brutos para Exp. 1, 2, 3a e vetores para Exp. 3b]
assert MAIN_FRAC in FRACS
SEEDS = list(range(cfg.n_seeds))
ALL_ROWS = []
t0 = time.time()
for seed in SEEDS:
    for frac in FRACS:
        ALL_ROWS += run_trial(seed, frac, LAYER_MAIN, OBJECTIVES, tag="all_vary", keep=(frac == MAIN_FRAC), param_layer=PARAM_LAYER)
    ALL_ROWS += run_trial(seed, MAIN_FRAC, LAYER_MAIN, OBJECTIVES, split_seed=0, tag="split_fixed", keep=True, param_layer=PARAM_LAYER)
    print(f"seed {seed} concluída ({time.time()-t0:.0f}s)")
DF = pd.DataFrame(ALL_ROWS)
print(DF.shape)


# ============================================================================
# SECTION: Experimento 1 — Separar âncoras de treino e teste
# Source notebook cell: 23
# ============================================================================

# [Modelos: random, combined, param_wip, proc_focus_wip | Função: Formata tabelas do Experimento 1 com IC95% nos splits de treino e teste (âncoras científicas inéditas)]
def show(summ, index, metrics):
    t = fmt(summ[summ.metric.isin(metrics)], index)[metrics]
    return t.sort_index(key=lambda idx: idx.map(lambda x: METHOD_ORDER.index(x) if x in METHOD_ORDER else x))

def deltas_vs(df, keys, metrics, base="random", methods=None):
    methods = methods or [m for m in METHOD_ORDER if m in set(df.method) and m != base]
    out = []
    for m in methods:
        d = paired_delta(df, keys, "method", m, base, metrics)
        d.insert(0, "método", m)
        out.append(d.drop(columns=["comparação"]))
    return pd.concat(out, ignore_index=True)

D1 = DF[(DF["mode"] == "all_vary") & (DF.layer == LAYER_MAIN)]
D1m = D1[D1.frac == MAIN_FRAC]
n_te = N_A - int(round(MAIN_FRAC * N_A))
print(f"Fração de treino = {MAIN_FRAC} → ~{N_A - n_te} âncoras de treino / ~{n_te} de teste.")
print(f"Acaso no teste: Recall@{TOP_K} ≈ {TOP_K}/{n_te} = {TOP_K/n_te:.2f} | Mean_Rank ≈ {(n_te+1)/2:.1f} | Neighbor_Prob ≈ {TOP_K/n_te:.2f} | Spearman ≈ 0.\n")

s1 = summarize(D1m[D1m.split.isin(["train", "test"])], ["split", "method"], ALL_METRICS)
print("Média [IC95%] por split e método")
display(show(s1, ["split", "method"], ["Recall@K", "nDCG@K", "Spearman", "Mean_Rank", "Neighbor_Prob", "nDCG@K_gold", "Spearman_gold"]))


# ============================================================================
# SECTION: Experimento 1 — Separar âncoras de treino e teste
# Source notebook cell: 24
# ============================================================================

# [Modelos: random, combined, param_wip, proc_focus_wip | Função: Calcula gap treino-teste, ganhos pareados contra random/combined/param_wip, diagnóstico radial de normas e curva de aprendizado no Exp. 1]
sig_cols = ["Recall@K", "Spearman", "Mean_Rank", "Neighbor_Prob", "nDCG@K_gold", "Spearman_gold"]
print("Gap de generalização, Δ = treino − teste (pareado); em param_wip e proc_focus_wip ≈ 0 pois nunca treinam em ANCHOR_POOL")
_gap_methods = [m for m in ["combined", "param_wip", "proc_focus_wip"] if m in set(D1m.method)]
gap = paired_delta(D1m[D1m.split.isin(["train", "test"]) & D1m.method.isin(_gap_methods)],
                   ["method"], "split", "train", "test", sig_cols)
display(gap.round(3))

print("\nGanho no TESTE sobre o EMBEDDING ALEATÓRIO ('random'): Δ = método − random (em Mean_Rank, Δ < 0 = posição melhor)")
dt_rand = deltas_vs(D1m[D1m.split == "test"], ["split"], sig_cols, base="random")
display(dt_rand.round(3))

print("\nComparação pareada no TESTE contra `combined` (Regime Restrito L18): Δ = método − combined")
_c_cmp_methods = [m for m in ["param_wip", "proc_focus_wip"] if m in set(D1m.method)]
dt_comb = deltas_vs(D1m[D1m.split == "test"], ["split"], sig_cols, base="combined", methods=_c_cmp_methods)
display(dt_comb.round(3))

print("\nComparação pareada no TESTE contra `param_wip` (Método B, m=512): Δ = método − param_wip")
_pw_cmp_methods = [m for m in ["combined", "proc_focus_wip"] if m in set(D1m.method)]
dt_pw = deltas_vs(D1m[D1m.split == "test"], ["split"], sig_cols, base="param_wip", methods=_pw_cmp_methods)
display(dt_pw.round(3))

# [Modelos: random, combined, param_wip, proc_focus_wip | Função: Compara a norma mediana no espaço nativo do GPT-2 e no espaço branqueado WIP]
_wip_diag = []
for _m in METHOD_ORDER:
    if _m in VECTORS[("all_vary", 0)]:
        _V = VECTORS[("all_vary", 0)][_m].to(DEVICE)
        _norm_med = float((_V - STUDENT_SHARED_WHITENER["mu"]).norm(dim=1).median().item())
        _w_norms = apply_whitener(_V, STUDENT_SHARED_WHITENER).norm(dim=1).median().item()
        _wip_diag.append({"method": _m, "Norma_Mediana_GPT2": round(_norm_med, 4), "Norma_WIP_Mediana": round(_w_norms, 4)})
print("\nEscala geométrica livre/nativa vs fixa (seed 0):")
display(pd.DataFrame(_wip_diag))

# [Modelos: random, combined, param_wip, proc_focus_wip | Função: Plota curva de aprendizado em Recall@K e Spearman_gold conforme a fração de âncoras científicas]
lc = summarize(D1[D1.split == "test"], ["frac", "method"], ["Recall@K", "Spearman_gold"])
fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.5))
_lc_order = [m for m in METHOD_ORDER if m in set(lc.method)]
for ax, metric in zip(axes, ["Recall@K", "Spearman_gold"]):
    for m in _lc_order:
        s = lc[(lc.method == m) & (lc.metric == metric)].sort_values("frac")
        ax.plot(s.frac, s["mean"], marker="o", ms=3.5, label=m)
        ax.fill_between(s.frac, s.lo, s.hi, alpha=0.10)
    ax.set_xlabel("fração de âncoras científicas no treino (N/A para V_shared)"); ax.set_ylabel(metric + " (teste)")
    ax.set_title(f"Curva de aprendizado: {metric}")
axes[0].legend(fontsize=8.5, ncol=2)
plt.tight_layout(); plt.show()


# ============================================================================
# SECTION: Experimento 2 — Estabilidade entre seeds
# Source notebook cell: 27
# ============================================================================

# [Modelos: random, combined, param_wip, proc_focus_wip | Função: Analisa estabilidade entre seeds (all_vary vs split_fixed), taxa de vitórias pareadas e consistência Jaccard dos vizinhos Top-K no Exp. 2]
D2 = DF[(DF.layer == LAYER_MAIN) & (DF.frac == MAIN_FRAC) & (DF.split == "test")]
per_seed = (D2.groupby(["mode", "method", "seed"])[["Recall@K", "Spearman", "Spearman_gold"]].mean().reset_index())
agg = per_seed.groupby(["mode", "method"])[["Recall@K", "Spearman", "Spearman_gold"]].agg(["mean", "std", "min", "max"]).round(3)
print("Distribuição das médias POR SEED (teste)")
display(agg.sort_index(key=lambda idx: idx.map(lambda x: METHOD_ORDER.index(x) if x in METHOD_ORDER else x)))

piv = per_seed[per_seed["mode"] == "all_vary"].pivot(index="seed", columns="method", values="Recall@K")
wins_vs_random = {m: float((piv[m] > piv["random"]).mean()) for m in ["combined", "param_wip", "proc_focus_wip"] if m in piv.columns and "random" in piv.columns}
wins_vs_combined = {m: float((piv[m] > piv["combined"]).mean()) for m in ["param_wip", "proc_focus_wip"] if m in piv.columns and "combined" in piv.columns}
wins_vs_param_wip = {m: float((piv[m] > piv["param_wip"]).mean()) for m in ["combined", "proc_focus_wip"] if m in piv.columns and "param_wip" in piv.columns}
print("\nFração de seeds (all_vary, Recall@K no teste):")
print("  • vs random:   ", {k: round(v, 2) for k, v in wins_vs_random.items()})
print("  • vs combined: ", {k: round(v, 2) for k, v in wins_vs_combined.items()})
print("  • vs param_wip:", {k: round(v, 2) for k, v in wins_vs_param_wip.items()})

def mean_pairwise_jaccard(tag, method):
    seeds = sorted(s for (t, s, m) in TOPK if t == tag and m == method)
    vals = []
    for ti in range(N_T):
        sets = [set(TOPK[(tag, s, method)][ti].tolist()) for s in seeds]
        vals += [len(a & b) / len(a | b) for a, b in itertools.combinations(sets, 2)]
    return float(np.mean(vals)) if vals else np.nan

_jac_methods = [m for m in METHOD_ORDER if m in set(D2.method)]
jac = pd.DataFrame({"Jaccard médio dos top-K entre seeds (split fixo)":
                    {m: mean_pairwise_jaccard("split_fixed", m) for m in _jac_methods}}).round(3)
display(jac)

fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6), sharey=True)
for ax, mode in zip(axes, ["all_vary", "split_fixed"]):
    sub = per_seed[per_seed["mode"] == mode]
    ms = [m for m in METHOD_ORDER if m in set(sub.method)]
    ax.boxplot([sub[sub.method == m]["Recall@K"].values for m in ms], showmeans=True)
    ax.set_xticks(range(1, len(ms) + 1)); ax.set_xticklabels(ms, rotation=20, ha="right", fontsize=9)
    ax.set_title(f"Recall@K no teste por seed — {mode}")
plt.tight_layout(); plt.show()


# ============================================================================
# SECTION: Experimento 3 — Contextos novos, Uso Funcional e Posição no Vocabulário
# Source notebook cell: 30
# ============================================================================

# [Modelos: random, combined, param_wip, proc_focus_wip | Função: Avalia generalização para contextos inéditos no professor (test_newctx) e deltas contra random, combined e param_wip no Exp. 3a]
D3 = D1m[D1m.split.isin(["test", "test_newctx"])]
s3 = summarize(D3, ["split", "method"], ["Recall@K", "nDCG@K", "Spearman", "Mean_Rank", "Neighbor_Prob", "nDCG@K_gold", "Spearman_gold"])
print("3a — relações do professor em contextos de TREINO (test) vs NOVOS (test_newctx), âncoras de teste")
display(show(s3, ["split", "method"], ["Recall@K", "nDCG@K", "Spearman", "Mean_Rank", "Neighbor_Prob", "nDCG@K_gold", "Spearman_gold"]))
_m_nc = ["Recall@K", "Spearman", "Mean_Rank", "Neighbor_Prob", "Spearman_gold"]
print("\nGanho sobre embedding aleatório ('random') em contextos NOVOS:")
display(deltas_vs(D3[D3.split == "test_newctx"], ["split"], _m_nc, base="random").round(3))
_nc_c_list = [m for m in ["param_wip", "proc_focus_wip"] if m in set(D3.method)]
print("\nComparação pareada em contextos NOVOS contra `combined`:")
display(deltas_vs(D3[D3.split == "test_newctx"], ["split"], _m_nc, base="combined", methods=_nc_c_list).round(3))
_nc_pw_list = [m for m in ["combined", "proc_focus_wip"] if m in set(D3.method)]
print("\nComparação pareada em contextos NOVOS contra `param_wip`:")
display(deltas_vs(D3[D3.split == "test_newctx"], ["split"], _m_nc, base="param_wip", methods=_nc_pw_list).round(3))


# ============================================================================
# SECTION: Experimento 3 — Contextos novos, Uso Funcional e Posição no Vocabulário
# Source notebook cell: 31
# ============================================================================

# [Modelos: random, combined, param_wip, proc_focus_wip | Função: Mede uso funcional real nos logits do GPT-2 (perplexidade NLL das definições, Acc@1, MRR, Prob e posição exata frente ao vocabulário completo)]
# ---------- 3b. teste funcional no receptor ----------
ITEMS = []
for t, w in enumerate(TARGETS):
    suf = student_tok(" " + GLOSS[w] + ".", add_special_tokens=False)["input_ids"]
    w_orig = student_tok(" " + w, add_special_tokens=False)["input_ids"]
    for p in FUNC_PREFIXES:
        ITEMS.append(dict(t=t, pre=student_tok(p, add_special_tokens=False)["input_ids"], w=w_orig, suf=suf))
QA_ITEMS = [(t, student_tok(q.format(g=GLOSS[w]), add_special_tokens=False)["input_ids"])
            for t, w in enumerate(TARGETS) for q in QA_PROMPTS]

def _pad(seqs):
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), PAD_ID, dtype=torch.long)
    att = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s); att[i, :len(s)] = 1
    return ids.to(DEVICE), att.to(DEVICE)

@torch.inference_mode()
def gloss_nll(variant, bs=32):
    """NLL médio por token da definição, dado prefixo + palavra. variant: 'new' (token novo) | 'orig' (subtokens)."""
    seqs, starts = [], []
    for it in ITEMS:
        wi = [NEW_IDS[it["t"]]] if variant == "new" else it["w"]
        seqs.append(it["pre"] + wi + it["suf"]); starts.append(len(it["pre"]) + len(wi))
    out = np.zeros(len(seqs))
    for i in range(0, len(seqs), bs):
        ids, att = _pad(seqs[i:i + bs])
        logp = F.log_softmax(student(input_ids=ids, attention_mask=att).logits.float()[:, :-1], -1)
        tok_lp = logp.gather(2, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
        for b in range(ids.shape[0]):
            out[i + b] = -tok_lp[b, starts[i + b] - 1: len(seqs[i + b]) - 1].mean().item()
    return np.bincount([it["t"] for it in ITEMS], weights=out, minlength=N_T) / len(FUNC_PREFIXES)

@torch.inference_mode()
def identification(bs=32):
    """Além de Acc@1/MRR entre os novos tokens, calcula a probabilidade softmax e a posição exata
    do token certo tanto dentre os N_T novos tokens (Prob_New, Rank_New) quanto frente a TODO o vocabulário do GPT-2 (Prob_Vocab, Rank_Vocab, Pct_Vocab)."""
    n_items = len(QA_ITEMS)
    ranks_new = np.zeros(n_items)
    probs_new = np.zeros(n_items)
    ranks_vocab = np.zeros(n_items)
    probs_vocab = np.zeros(n_items)
    V_tot = student.get_output_embeddings().weight.shape[0]
    for i in range(0, n_items, bs):
        chunk = QA_ITEMS[i:i + bs]
        ids, att = _pad([c[1] for c in chunk])
        logits = student(input_ids=ids, attention_mask=att).logits.float()
        last = att.sum(1) - 1
        for b, (t, _) in enumerate(chunk):
            full_l = logits[b, last[b]]
            new_id = NEW_IDS[t]
            l_new = full_l[NEW_IDS]
            ranks_new[i + b] = 1 + int((l_new > l_new[t]).sum().item())
            probs_new[i + b] = F.softmax(l_new, dim=-1)[t].item()
            ranks_vocab[i + b] = 1 + int((full_l > full_l[new_id]).sum().item())
            probs_vocab[i + b] = F.softmax(full_l, dim=-1)[new_id].item()
    tgt = np.array([c[0] for c in QA_ITEMS])
    n_q = len(QA_PROMPTS)
    acc = np.bincount(tgt, weights=(ranks_new == 1).astype(float), minlength=N_T) / n_q
    mrr = np.bincount(tgt, weights=1.0 / ranks_new, minlength=N_T) / n_q
    p_new = np.bincount(tgt, weights=probs_new, minlength=N_T) / n_q
    r_new = np.bincount(tgt, weights=ranks_new, minlength=N_T) / n_q
    p_voc = np.bincount(tgt, weights=probs_vocab, minlength=N_T) / n_q
    r_voc = np.bincount(tgt, weights=ranks_vocab, minlength=N_T) / n_q
    pct_voc = 100.0 * (1.0 - (r_voc - 1.0) / max(V_tot - 1, 1))
    return acc, mrr, p_new, r_new, p_voc, r_voc, pct_voc, V_tot

FUNC_ROWS = []
V_TOT = student.get_output_embeddings().weight.shape[0]
for seed in SEEDS:
    vecs = dict(VECTORS[("all_vary", seed)])
    if "random" not in vecs:
        g = torch.Generator().manual_seed(4000 + seed)
        vecs["random"] = finalize(MU + C_REF.unsqueeze(1) * F.normalize(torch.randn(N_T, HS, generator=g).to(DEVICE), dim=1)).cpu()
    for name, V in vecs.items():
        set_new_rows(V.to(DEVICE))
        nll = gloss_nll("new")
        acc, mrr, p_new, r_new, p_voc, r_voc, pct_voc, V_TOT = identification()
        for t in range(N_T):
            FUNC_ROWS.append(dict(
                seed=seed, method=name, target=TARGETS[t],
                NLL=nll[t], **{"Acc@1": acc[t], "MRR": mrr[t]},
                Prob_New=p_new[t], Rank_New=r_new[t], Prob_Vocab=p_voc[t], Rank_Vocab=r_voc[t], Pct_Vocab=pct_voc[t]
            ))
DFF = pd.DataFrame(FUNC_ROWS)

F_ORDER = ["random", "combined", "param_wip", "proc_focus_wip"]
FUNC_METRICS = ["NLL", "Acc@1", "MRR", "Prob_New", "Rank_New", "Prob_Vocab", "Rank_Vocab", "Pct_Vocab"]
sf = summarize(DFF, ["method"], FUNC_METRICS)
t = fmt(sf, ["method"])[FUNC_METRICS].reindex([m for m in F_ORDER if m in set(DFF.method)])
print(f"3b — Uso funcional e posição entre todas as {V_TOT} palavras do GPT-2 (Rank menor = melhor; Prob/Pct maior = melhor)")
display(t)
chance_mrr = float(np.mean(1.0 / np.arange(1, N_T + 1)))
print(f"Acaso: Acc@1 = {1/N_T:.3f} | MRR = {chance_mrr:.3f} | Prob_New = {1/N_T:.3f} | Rank_New = {(N_T+1)/2:.1f} | Rank_Vocab ≈ {V_TOT/2:.0f} (50.0%)")

# Δ pareado: método − referência (random, combined, param_wip)
DFF["grupo"] = "todos"
dd = []
_dd_targets = [m for m in ["combined", "param_wip", "proc_focus_wip"] if m in set(DFF.method)]
for ref in ["random", "combined", "param_wip"]:
    if ref not in set(DFF.method):
        continue
    for m in _dd_targets:
        if m == ref:
            continue
        d = paired_delta(DFF, ["grupo"], "method", m, ref, ["NLL", "Acc@1", "Prob_New", "Rank_New", "Rank_Vocab", "Pct_Vocab"])
        d.insert(0, "referência", ref); d.insert(0, "método", m)
        dd.append(d.drop(columns=["grupo"]))
print("\nΔ pareado = método − referência (NLL/Rank negativos = melhor; Acc@1/Prob/Pct positivos = melhor)")
display(pd.concat(dd, ignore_index=True).round(4))


# ============================================================================
# SECTION: Experimento 4 — Varredura de camadas do MLP (`combined` vs. `param_wip` vs. `proc_focus_wip`)
# Source notebook cell: 34
# ============================================================================

# [Modelos: random, combined, param_wip, proc_focus_wip | Função: Varre camadas do Qwen2.5 avaliando eficiência de transferência em profundidade entre `combined`, `param_wip` e `proc_focus_wip`]
LAYER_PRIMARY = "Spearman_gold"
_exp4_methods = ["combined", "param_wip", "proc_focus_wip"]
rows, t0 = [], time.time()
for layer in LAYERS:
    for seed in SEEDS:
        rows += run_trial(seed, MAIN_FRAC, layer, _exp4_methods,
                          tag="layers", param_layer=layer)
    if layer % 4 == 0 or layer == LAYERS[-1]:
        print(f"camada {layer} ({time.time()-t0:.0f}s)")
DFL = pd.DataFrame(rows)

DL = DFL[DFL.split == "test"]
sl = summarize(DL, ["layer", "method"], [LAYER_PRIMARY, "nDCG@K_gold", "P@K_gold"])
sl_nc = summarize(DFL[DFL.split == "test_newctx"], ["layer", "method"], ["Recall@K", "Spearman"])

fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))
_plot_styles = [
    ("proc_focus_wip", "C0", "-"),
    ("param_wip", "C4", "-."),
    ("combined", "C1", "--"),
    ("random", "C3", ":"),
]
for ax, metric, splt in [(axes[0], LAYER_PRIMARY, sl), (axes[1], "nDCG@K_gold", sl)]:
    for m, c, ls in _plot_styles:
        s = splt[(splt.method == m) & (splt.metric == metric)].sort_values("layer")
        if len(s) == 0:
            continue
        ax.plot(s.layer, s["mean"], marker="o", ms=3, color=c, ls=ls, label=m)
        ax.fill_between(s.layer, s.lo, s.hi, color=c, alpha=0.10)
    ax.axvline(PARAM_LAYER, color="C0", ls=":", alpha=0.7, label=f"PARAM_LAYER={PARAM_LAYER}")
    ax.axvline(LAYER_MAIN, color="C1", ls=":", alpha=0.7, label=f"LAYER_MAIN={LAYER_MAIN}")
    ax.axvline(PT_BRIDGE_LAYER, color="C2", ls="--", alpha=0.7, label=f"PT_BRIDGE_LAYER={PT_BRIDGE_LAYER}")
    ax.set_xlabel("camada do MLP do professor (0 = primeira)"); ax.set_ylabel(metric + " (âncoras de teste)")
    ax.set_title(metric)
axes[0].legend(fontsize=8.0, ncol=2)
plt.tight_layout(); plt.show()

out = fmt(sl[(sl.method == LAYER_OBJECTIVE)], ["layer"])[[LAYER_PRIMARY, "nDCG@K_gold", "P@K_gold"]]
for _col_m, _lbl in [("param_wip", "param_wip [B]"), ("combined", "combined (restrito)"), ("random", "random")]:
    if len(sl[sl.method == _col_m]) > 0:
        _fm = fmt(sl[sl.method == _col_m], ["layer"])
        if LAYER_PRIMARY in _fm.columns:
            out[_lbl] = _fm[LAYER_PRIMARY]
out["Recall@K (ctx novos)"] = fmt(sl_nc[(sl_nc.method == LAYER_OBJECTIVE)], ["layer"])["Recall@K"]
display(out)


# ============================================================================
# SECTION: Experimento 4 — Varredura de camadas do MLP (`combined` vs. `param_wip` vs. `proc_focus_wip`)
# Source notebook cell: 35
# ============================================================================

# [Modelos: random, combined, param_wip, proc_focus_wip | Função: Identifica a melhor camada observada para `proc_focus_wip` no Exp. 4 (comparando com `param_wip`, `combined` e `random`) e camadas estatisticamente indistinguíveis]
def layer_mat(layer, m_name=LAYER_OBJECTIVE):
    return _mat(DL[(DL.layer == layer) & (DL.method == m_name)], LAYER_PRIMARY)

means = {l: np.nanmean(layer_mat(l).values) for l in LAYERS}
BEST_LAYER = max(means, key=means.get)
Mb = layer_mat(BEST_LAYER)
indist = []
for l in LAYERS:
    if l == BEST_LAYER:
        continue
    Ml = layer_mat(l)
    ri, ci = Mb.index.intersection(Ml.index), Mb.columns.intersection(Ml.columns)
    mean, lo, hi = cluster_bootstrap(Mb.loc[ri, ci].values - Ml.loc[ri, ci].values)
    if lo <= 0 <= hi:
        indist.append(l)
rand_ref = float(np.nanmean(_mat(DL[(DL.layer == BEST_LAYER) & (DL.method == "random")], LAYER_PRIMARY).values))
print(f"Melhor camada para {LAYER_OBJECTIVE} por {LAYER_PRIMARY}: {BEST_LAYER} (média {means[BEST_LAYER]:.3f}; random {rand_ref:.3f})")
for _m_aux in ["param_wip", "combined"]:
    if _m_aux in set(DL.method):
        _m_means = {l: np.nanmean(layer_mat(l, _m_aux).values) for l in LAYERS}
        _bl = max(_m_means, key=_m_means.get)
        print(f"  Referência {_m_aux:16s}: melhor camada = {_bl} (média {_m_means[_bl]:.3f})")
print(f"Camadas selecionadas sem vazamento: PARAM_LAYER={PARAM_LAYER} | LAYER_MAIN={LAYER_MAIN} | PT_BRIDGE_LAYER={PT_BRIDGE_LAYER}")
print(f"Camadas estatisticamente indistinguíveis da melhor (IC95% do Δ contém 0): {indist}")


# ============================================================================
# SECTION: Experimento 5 — Transferência Cross-Lingual: Português (`Qwen2.5`) → Inglês (`GPT-2`)
# Source notebook cell: 38
# ============================================================================

# PT_EN_PAIRS, PT_EN_CAL_PAIRS (120 pares) e PT_TEMPLATES (5 moldes) já foram declarados na Seção 2 e excluídos de SHARED_WORDS (zero vazamento)
# [Modelos: random, combined, param_wip, proc_focus_wip | Função: Configura conjuntos de teste PT→EN e âncoras seguras para o Exp. 5 entre Qwen2.5 e GPT-2]
if N_T >= len(PT_EN_PAIRS):
    ACTIVE_PAIRS = list(PT_EN_PAIRS)
else:
    ACTIVE_PAIRS = PT_EN_PAIRS[:min(3, N_T)] + PT_EN_PAIRS[9:min(11, 9 + N_T)] + PT_EN_PAIRS[15:18]
    ACTIVE_PAIRS = ACTIVE_PAIRS[:N_T]
N_PT = len(ACTIVE_PAIRS)
PT_WORDS = [p[0] for p in ACTIVE_PAIRS]
EN_WORDS = [p[1] for p in ACTIVE_PAIRS]
PT_GROUPS = [p[2] for p in ACTIVE_PAIRS]
PT_IDS = NEW_IDS[:N_PT]

SAFE_ANCH_IDX = np.array([i for i, a in enumerate(ANCHORS) if a.lower() not in {w.lower() for w in EN_WORDS}], dtype=int)
print(f"Exp. 5: {N_PT} pares PT→EN ({sum(g=='non_cognate' for g in PT_GROUPS)} não-cognatos, "
      f"{sum(g=='cognate_tech' for g in PT_GROUPS)} cognatos, {sum(g=='abstract_general' for g in PT_GROUPS)} gerais/abstratas) | "
      f"{len(SAFE_ANCH_IDX)}/{N_A} âncoras científicas seguras | {len(PT_EN_CAL_PAIRS)} pares PT_EN_CAL_PAIRS | PT_BRIDGE_LAYER={PT_BRIDGE_LAYER}")

# [Modelos: combined | Função: Extrai assinaturas em Português em LAYER_MAIN do Qwen2.5 e calcula similaridades cosseno centralizadas contra âncoras SAFE_ANCH_IDX]
SIG_PT = extract_signatures(PT_WORDS, PT_TEMPLATES)
pt_tmpl_idx = list(range(len(PT_TEMPLATES)))
en_tmpl_idx = list(range(cfg.n_train_templates))
X_T_pt_raw = SIG_PT[:, pt_tmpl_idx, LAYER_MAIN].to(DEVICE).float()
X_T_an_raw = SIG_TRAIN[N_T:][:, en_tmpl_idx, LAYER_MAIN].to(DEVICE).float()
x_pt_m = X_T_pt_raw.mean(1)
x_an_m = X_T_an_raw.mean(1)
x_pt_c = x_pt_m - x_pt_m.mean(0, keepdim=True)
x_an_c = x_an_m - x_an_m.mean(0, keepdim=True)
R_PT_COS_ALL = (F.normalize(x_pt_c, dim=1) @ F.normalize(x_an_c, dim=1).T).cpu()

# [Modelos: param_wip | Função: Extrai representações PT em PARAM_LAYER do Qwen2.5 e estima deslocamento médio único Δ_{PT→EN} nos 40 pares base para preservar o Método B]
PT_CAL_B = PT_EN_CAL_PAIRS[:40]
X_T_PT_TEST = extract_single_layer_mean(PT_WORDS, PARAM_PT_TEMPLATES, PARAM_LAYER, batch_size=32)
X_T_PT_CAL  = extract_single_layer_mean([p[0] for p in PT_CAL_B], PARAM_PT_TEMPLATES, PARAM_LAYER, batch_size=32)
X_T_EN_CAL  = extract_single_layer_mean([p[1] for p in PT_CAL_B], PARAM_TEMPLATES, PARAM_LAYER, batch_size=32)
DELTA_PT_TO_EN = (X_T_EN_CAL - X_T_PT_CAL).mean(dim=0, keepdim=True)
X_T_PT_SHIFTED = X_T_PT_TEST + DELTA_PT_TO_EN

# [Modelos: proc_focus_wip | Função: Alinha PT→EN no espaço WIP de PT_BRIDGE_LAYER e LAYER_MAIN usando os 120 pares PT_EN_CAL_PAIRS com núcleo local estilo SALT + Ridge (sem vazamento de PT_EN_PAIRS)]
def align_pt_to_en_wip(X_pt_test, X_pt_cal, X_en_cal, w_T_en):
    """Mapeia ativações PT para o espaço inglês do professor no espaço WIP via kernel local SALT + ajuste residual Ridge calibrado por 5-fold CV em PT_EN_CAL_PAIRS."""
    X_pt_cal_d = X_pt_cal.to(DEVICE).float()
    X_en_cal_d = X_en_cal.to(DEVICE).float()
    X_pt_tst_d = X_pt_test.to(DEVICE).float()

    w_T_pt = fit_whitener(X_pt_cal_d, shrinkage=WIP_SHRINKAGE_PARAM)
    X_pt_cal_w = apply_whitener(X_pt_cal_d, w_T_pt)
    X_pt_tst_w = apply_whitener(X_pt_tst_d, w_T_pt)
    X_en_cal_w = apply_whitener(X_en_cal_d, w_T_en)

    n_cal = X_pt_cal_w.shape[0]
    rs_cv = np.random.RandomState(5151)
    perm_cv = rs_cv.permutation(n_cal)
    folds = np.array_split(perm_cv, 5)

    def _map_fold(Xq, Xpt_tr, Xen_tr, tau_s, lam_r, mix_r):
        w_k = F.softmax((F.normalize(Xq, dim=1) @ F.normalize(Xpt_tr, dim=1).T) / float(tau_s), dim=1)
        pred_salt = Xq + w_k @ (Xen_tr - Xpt_tr)
        if float(mix_r) <= 0.0:
            return pred_salt
        W_lin = _fit_procrustes_or_ridge_wip(Xpt_tr, Xen_tr, lam_r)
        pred_lin = Xq @ W_lin
        return (1.0 - float(mix_r)) * pred_salt + float(mix_r) * pred_lin

    best_cfg = (-1e9, (SALT_CAL_TEMP, 5.0, 0.0))
    for tau_s in (0.08, SALT_CAL_TEMP, 0.30):
        for mix_r in (0.0, 0.25, 0.50):
            lams_try = (0.0,) if mix_r == 0.0 else tuple(SALT_RIDGE_GRID)
            for lam_r in lams_try:
                mrr_acc, cos_acc = [], []
                for f_va in folds:
                    f_tr = np.setdiff1d(perm_cv, f_va, assume_unique=False)
                    pred_va = _map_fold(X_pt_cal_w[f_va], X_pt_cal_w[f_tr], X_en_cal_w[f_tr], tau_s, lam_r, mix_r)
                    sim_ev = F.normalize(pred_va, dim=1) @ F.normalize(X_en_cal_w[f_va], dim=1).T
                    ranks = 1 + (sim_ev > sim_ev.diag().unsqueeze(1)).sum(dim=1)
                    mrr_acc.append(float((1.0 / ranks.float()).mean().item()))
                    cos_acc.append(float(sim_ev.diag().mean().item()))
                sc = float(np.mean(mrr_acc)) + 0.25 * float(np.mean(cos_acc))
                if sc > best_cfg[0]:
                    best_cfg = (sc, (tau_s, lam_r, mix_r))

    tau_best, lam_best, mix_best = best_cfg[1]
    mapped_w = _map_fold(X_pt_tst_w, X_pt_cal_w, X_en_cal_w, tau_best, lam_best, mix_best)
    return unwhiten(mapped_w, w_T_en).detach(), (tau_best, lam_best, mix_best)

X_T_PT_TEST_C = extract_single_layer_mean(PT_WORDS, PT_TEMPLATES, PT_BRIDGE_LAYER, batch_size=32)
_pt_li = LAYERS.index(int(PT_BRIDGE_LAYER))
X_T_PT_CAL_C = SIG_PT_CAL_SCAN[:, _pt_li].float()
X_T_EN_CAL_C = SIG_EN_CAL_SCAN[:, _pt_li].float()

if int(PT_BRIDGE_LAYER) != int(LAYER_MAIN):
    X_T_PT_TEST_SEM_C = SIG_PT[:, pt_tmpl_idx, LAYER_MAIN].mean(1).float()
    if int(LAYER_MAIN) in LAYERS:
        _sem_li = LAYERS.index(int(LAYER_MAIN))
        X_T_PT_CAL_SEM_C = SIG_PT_CAL_SCAN[:, _sem_li].float()
        X_T_EN_CAL_SEM_C = SIG_EN_CAL_SCAN[:, _sem_li].float()
    else:
        X_T_PT_CAL_SEM_C = extract_single_layer_mean([p[0] for p in PT_EN_CAL_PAIRS], PT_TEMPLATES, LAYER_MAIN, batch_size=32)
        X_T_EN_CAL_SEM_C = extract_single_layer_mean([p[1] for p in PT_EN_CAL_PAIRS], PARAM_TEMPLATES, LAYER_MAIN, batch_size=32)
else:
    X_T_PT_TEST_SEM_C = None

# Embeddings no receptor (GPT-2): tradução verdadeira em Inglês e inicialização interna subword PT
E_EN_TRUE = torch.stack([piece_mean(w_en, W0) for w_en in EN_WORDS]).to(DEVICE)
E_PT_INIT = torch.stack([piece_mean(w_pt, W0) for w_pt in PT_WORDS]).to(DEVICE)
C_REF_PT = (E_PT_INIT - MU).norm(dim=1)

def finalize_pt(V):
    return MU + C_REF_PT.unsqueeze(1) * F.normalize(V - MU, dim=1)

@torch.no_grad()
def set_pt_rows(V_pt):
    emb = student.get_input_embeddings().weight
    emb[PT_IDS[0]:PT_IDS[-1] + 1].copy_(V_pt.to(emb.device, emb.dtype))
    head = student.get_output_embeddings().weight
    if head.data_ptr() != emb.data_ptr():
        head[PT_IDS[0]:PT_IDS[-1] + 1].copy_(V_pt.to(head.device, head.dtype))

# [Modelos: combined | Função: Otimiza vetores PT restritos contra SAFE_ANCH_IDX científicas em GPT-2]
def fit_pt_vectors_restricted(init_pt, rel_pt_tr, tr_idx, objective="combined"):
    """Otimização no Regime Restrito ('combined') usando SAFE_ANCH_IDX científicas."""
    V = nn.Parameter(init_pt.clone())
    opt = torch.optim.Adam([V], lr=LR)
    A_tr = A_C[torch.as_tensor(tr_idx, device=DEVICE)]
    rel = rel_pt_tr.to(DEVICE).float()
    for _ in range(cfg.epochs):
        opt.zero_grad()
        lc, lr_ = per_target_losses(V, rel, A_tr)
        loss = (lc + LAMBDA_RANK * lr_).sum()
        loss.backward(); opt.step()
    return V.detach()

TRAD_PROMPTS = [(i, f'"{w_en}" in Portuguese is:') for i, w_en in enumerate(EN_WORDS)] + \
               [(i, f'The English word "{w_en}" translated into Portuguese is:') for i, w_en in enumerate(EN_WORDS)]
TRAD_TOK = [(i, student_tok(p, add_special_tokens=False)["input_ids"]) for i, p in TRAD_PROMPTS]
CTX_TOK  = [(i, student_tok(p[4], add_special_tokens=False)["input_ids"]) for i, p in enumerate(ACTIVE_PAIRS)]
CTX_FULL = [(i, student_tok(p[4], add_special_tokens=False)["input_ids"],
             student_tok(" " + p[5], add_special_tokens=False)["input_ids"]) for i, p in enumerate(ACTIVE_PAIRS)]

W_ORIG_U = F.normalize(W0[:ORIG_VOCAB].float().to(DEVICE) - MU, dim=1)
E_EN_TRUE_U = F.normalize(E_EN_TRUE - MU, dim=1)

@torch.inference_mode()
def eval_pt_next_token(items_tok, pt_ids):
    """Mede Acc@1, Prob_New, Rank_New, Prob_Vocab, Rank_Vocab e Pct_Vocab nos logits de next-token do GPT-2."""
    n_it = len(items_tok)
    V_tot = student.get_output_embeddings().weight.shape[0]
    acc, p_new, r_new, p_voc, r_voc = (np.zeros(n_it) for _ in range(5))
    for s in range(0, n_it, 16):
        ch = items_tok[s:s + 16]
        ids, att = _pad([c[1] for c in ch])
        logits = student(input_ids=ids, attention_mask=att).logits.float()
        last = att.sum(1) - 1
        for b, (ti, _) in enumerate(ch):
            full_l = logits[b, last[b]]
            l_pt = full_l[pt_ids]
            rn = 1 + int((l_pt > l_pt[ti]).sum().item())
            acc[s + b] = float(rn == 1)
            r_new[s + b] = rn
            p_new[s + b] = F.softmax(l_pt, dim=-1)[ti].item()
            rv = 1 + int((full_l > full_l[pt_ids[ti]]).sum().item())
            r_voc[s + b] = rv
            p_voc[s + b] = F.softmax(full_l, dim=-1)[pt_ids[ti]].item()
    tgt = np.array([c[0] for c in items_tok])
    cnt = np.maximum(np.bincount(tgt, minlength=N_PT), 1)
    rv_m = np.bincount(tgt, weights=r_voc, minlength=N_PT) / cnt
    return (np.bincount(tgt, weights=acc, minlength=N_PT) / cnt,
            np.bincount(tgt, weights=p_new, minlength=N_PT) / cnt,
            np.bincount(tgt, weights=r_new, minlength=N_PT) / cnt,
            np.bincount(tgt, weights=p_voc, minlength=N_PT) / cnt,
            rv_m,
            100.0 * (1.0 - (rv_m - 1.0) / max(V_tot - 1, 1)))

@torch.inference_mode()
def eval_pt_ctx_nll(pt_ids):
    nll = np.zeros(N_PT)
    for ti, pre, suf in CTX_FULL:
        seq = pre + [pt_ids[ti]] + suf
        x = torch.tensor([seq], device=DEVICE)
        lp = F.log_softmax(student(input_ids=x).logits.float()[:, :-1], -1)[0]
        tok_lp = lp.gather(1, x[:, 1:].T).squeeze(1)
        start = len(pre)
        nll[ti] = -tok_lp[start:len(seq) - 1].mean().item()
    return nll

EXP5_SEEDS = SEEDS[:min(3, len(SEEDS))]
EXP5_ROWS = []
VECTORS_PT = {}
FREE_NORM_METHODS_PT = {"param_wip", "proc_focus_wip"}

# [Modelos: random, combined, param_wip, proc_focus_wip | Função: Treina e avalia tradução PT→EN no vocabulário GPT-2 preservando norma nativa/livre em param_wip e proc_focus_wip]
for s_idx in EXP5_SEEDS:
    g_pt = torch.Generator().manual_seed(6000 + s_idx)
    rand_dir_pt = F.normalize(torch.randn(E_PT_INIT.shape, generator=g_pt).to(DEVICE), dim=1)
    V_pt_rand = MU + C_REF_PT.unsqueeze(1) * rand_dir_pt
    rms_pt = C_REF_PT.unsqueeze(1) / math.sqrt(HS)
    init_pt = E_PT_INIT + INIT_NOISE * rms_pt * torch.randn(E_PT_INIT.shape, generator=g_pt).to(DEVICE)

    bridge_pt = get_shared_bridge(PARAM_LAYER, split_seed=s_idx, param_seed=s_idx, verbose=False)
    is_custom_pt = (int(PT_BRIDGE_LAYER) != int(PARAM_LAYER))
    c_bridge_pt = get_c_bridge(
        PT_BRIDGE_LAYER, split_seed=s_idx, verbose=False,
        X_T_override=(X_T_SHARED_PT_BRIDGE if is_custom_pt else None),
        X_T_sem_override=(X_T_SHARED_SEM if is_custom_pt else None),
    )
    X_pt_aligned, _salt_cfg = align_pt_to_en_wip(X_T_PT_TEST_C, X_T_PT_CAL_C, X_T_EN_CAL_C, c_bridge_pt["w_T"])
    if X_T_PT_TEST_SEM_C is not None and c_bridge_pt["w_T_sem"] is not None:
        X_pt_aligned_sem, _ = align_pt_to_en_wip(X_T_PT_TEST_SEM_C, X_T_PT_CAL_SEM_C, X_T_EN_CAL_SEM_C, c_bridge_pt["w_T_sem"])
    else:
        X_pt_aligned_sem = None
    if s_idx == 0:
        print(f"Exp. 5 SALT-WIP config calibrado (5-fold CV em 120 pares): τ={_salt_cfg[0]}, λ={_salt_cfg[1]}, mix_lin={_salt_cfg[2]}")

    cand_pt = {
        "random": V_pt_rand,
        "combined": fit_pt_vectors_restricted(init_pt, R_PT_COS_ALL[:, SAFE_ANCH_IDX], SAFE_ANCH_IDX, "combined"),
        "param_wip": fit_param_wip_unrestricted(X_T_PT_SHIFTED, bridge_pt, noise_seed=s_idx),
        "proc_focus_wip": fit_proc_focus_wip(X_pt_aligned, c_bridge_pt, X_T_targets_sem=X_pt_aligned_sem),
    }

    for m_name, V_raw in cand_pt.items():
        # [Modelos: random, combined (usam finalize_pt em C_REF_PT) | param_wip, proc_focus_wip (preservam norma livre/nativa)]
        V_fin = V_raw if m_name in FREE_NORM_METHODS_PT else finalize_pt(V_raw)
        if s_idx == 0:
            VECTORS_PT[m_name] = V_fin.detach().cpu()

        V_u = F.normalize(V_fin - MU, dim=1)
        sim_cand = (V_u @ E_EN_TRUE_U.T).cpu().numpy()
        sim_en_diag = np.diag(sim_cand)
        sim_vocab_en = (V_u @ W_ORIG_U.T).cpu().numpy()
        sim_true_en_arr = (V_u * E_EN_TRUE_U).sum(1).cpu().numpy()

        set_pt_rows(V_fin)
        acc_tr, pnew_tr, rnew_tr, pvoc_tr, rvoc_tr, pct_tr = eval_pt_next_token(TRAD_TOK, PT_IDS)
        acc_cx, pnew_cx, rnew_cx, pvoc_cx, rvoc_cx, pct_cx = eval_pt_next_token(CTX_TOK, PT_IDS)
        nll_cx = eval_pt_ctx_nll(PT_IDS)

        for i in range(N_PT):
            row_c = sim_cand[i]
            r_cand_g = 1 + int((row_c > row_c[i]).sum())
            p_cand_g = float(np.exp((row_c[i] - row_c.max()) / 0.1) / np.exp((row_c - row_c.max()) / 0.1).sum())
            r_voc_en = 1 + int((sim_vocab_en[i] > float(sim_true_en_arr[i])).sum())
            pct_voc_en = 100.0 * (1.0 - (r_voc_en - 1.0) / max(ORIG_VOCAB - 1, 1))
            EXP5_ROWS.append(dict(
                seed=s_idx, method=m_name, group=PT_GROUPS[i], w_pt=PT_WORDS[i], w_en=EN_WORDS[i],
                Sim_Trad=float(sim_en_diag[i]), Acc1_Geom=float(r_cand_g == 1),
                Rank_Cand_Geom=float(r_cand_g), Prob_Cand_Geom=p_cand_g,
                Rank_Vocab_EN=float(r_voc_en), Pct_Vocab_EN=float(pct_voc_en),
                Acc1_Trad=float(acc_tr[i]), Prob_New_Trad=float(pnew_tr[i]), Rank_New_Trad=float(rnew_tr[i]),
                Prob_Vocab_Trad=float(pvoc_tr[i]), Rank_Vocab_Trad=float(rvoc_tr[i]), Pct_Vocab_Trad=float(pct_tr[i]),
                Acc1_Ctx=float(acc_cx[i]), Prob_New_Ctx=float(pnew_cx[i]), Rank_New_Ctx=float(rnew_cx[i]),
                Rank_Vocab_Ctx=float(rvoc_cx[i]), Pct_Vocab_Ctx=float(pct_cx[i]), NLL_Ctx=float(nll_cx[i]),
            ))

DF5 = pd.DataFrame(EXP5_ROWS)
M5_ORDER = ["random", "combined", "param_wip", "proc_focus_wip"]
print("\n5.1 — Visão Geral PT→EN: Geometria no Vocabulário GPT-2 | Prompt '\"X\" in Portuguese is:' | Contextos")
cols5 = ["Sim_Trad", "Acc1_Geom", "Rank_Vocab_EN", "Pct_Vocab_EN",
         "Acc1_Trad", "Prob_New_Trad", "Rank_New_Trad", "Rank_Vocab_Trad", "Pct_Vocab_Trad",
         "Acc1_Ctx", "Prob_New_Ctx", "Rank_Vocab_Ctx", "NLL_Ctx"]
display(DF5.groupby("method")[cols5].mean().reindex(M5_ORDER).round(4))

print("\n5.2 — Quebra por Grupo: Não-Cognatos vs Cognatos vs Palavras Gerais/Abstratas (disso, aquilo, como...)")
display(DF5.groupby(["group", "method"])[["Sim_Trad", "Rank_Vocab_EN", "Pct_Vocab_EN", "Prob_New_Trad", "Rank_Vocab_Trad", "Prob_New_Ctx", "NLL_Ctx"]].mean().round(4))

# [Modelos: random, combined, param_wip, proc_focus_wip | Função: Inspeção qualitativa de ranking Top-3 e continuação contextual no GPT-2 com tokens PT injetados]
pt_id_map = {PT_IDS[i]: " [PT:" + PT_WORDS[i] + "]" for i in range(N_PT)}
demo_words = [w for w in ["cérebro", "fotossíntese", "disso", "aquilo", "como"] if w in PT_WORDS]
print("\n5.3 — Exemplos qualitativos: 'random' vs 'combined' vs 'param_wip' vs 'proc_focus_wip'")
with torch.inference_mode():
    for m_q in M5_ORDER:
        print(f"\n--- Método PT→EN: {m_q} ---")
        set_pt_rows(VECTORS_PT[m_q].to(DEVICE))
        for w_pt in demo_words:
            idx = PT_WORDS.index(w_pt)
            w_en, ctx_pre = ACTIVE_PAIRS[idx][1], ACTIVE_PAIRS[idx][4]
            p_str = f'"{w_en}" in Portuguese is:'
            in_ids = student_tok(p_str, return_tensors="pt").to(DEVICE)
            probs = F.softmax(student(**in_ids).logits[0, -1].float(), dim=-1)
            rank_p = 1 + int((probs > probs[PT_IDS[idx]]).sum().item())
            prob_new_only = F.softmax(student(**in_ids).logits[0, -1, PT_IDS].float(), dim=-1)
            top3 = torch.topk(prob_new_only, k=min(3, N_PT)).indices.tolist()
            top3_lbl = [(PT_WORDS[j], round(prob_new_only[j].item(), 3)) for j in top3]
            seq_ctx = student_tok(ctx_pre, add_special_tokens=False)["input_ids"] + [PT_IDS[idx]]
            x_ctx = torch.tensor([seq_ctx], device=DEVICE)
            gen_ids = student.generate(input_ids=x_ctx, attention_mask=torch.ones_like(x_ctx),
                                       max_new_tokens=16, do_sample=False, pad_token_id=PAD_ID)[0].tolist()
            decoded = "".join(pt_id_map[t] if t in pt_id_map else student_tok.decode([t]) for t in gen_ids)
            print(f"  • {w_pt} ({w_en}) | Rank_Vocab={rank_p}/{ORIG_VOCAB+N_PT} | Top-3 novos={top3_lbl}")
            print(f"    Contexto: {decoded}")

# Restaura embeddings da seed 0 do experimento principal para manter integridade das células seguintes
_restore_key = "proc_focus_wip" if "proc_focus_wip" in VECTORS[("all_vary", 0)] else "combined"
set_new_rows(VECTORS[("all_vary", 0)][_restore_key].to(DEVICE))


# ============================================================================
# SECTION: Resumo final, verificações de integridade e exportação
# Source notebook cell: 40
# ============================================================================

# [Modelos: random, combined, param_wip, proc_focus_wip | Função: Imprime resumo consolidado dos Experimentos 1–5 para os 4 modelos selecionados, verifica integridade dos pesos congelados de Qwen2.5/GPT-2 e exporta tabelas para ./results_4modelos/]
def one(df, **kw):
    q = df
    for k, v in kw.items():
        q = q[q[k] == v]
    return q

def line(label, d):
    if d is None or len(d) == 0:
        return f"  {label}: n/d"
    r = d.iloc[0]
    col = "Δ"
    flag = "SIGNIFICATIVO" if r["significativo"] else "não significativo"
    return f"  {label}: Δ = {r[col]:+.3f}  IC95% [{r['lo']:+.3f}, {r['hi']:+.3f}]  → {flag}"

_vm = PRIMARY_BRIDGE["val_metrics"]
_cm = PRIMARY_C_BRIDGE["val_metrics"]
print("=" * 96)
print(f"RESUMO DOS EXPERIMENTOS (COMPARAÇÃO 4 MODELOS) — φ={PHI} | {cfg.teacher_id} → {cfg.student_id}")
print(f"Regime Restrito: {N_A} âncoras científicas, LAYER_MAIN={LAYER_MAIN}/{N_LAYERS-1} | V_shared: K={K_SHARED}, PARAM_LAYER={PARAM_LAYER}/{N_LAYERS-1}, PT_BRIDGE_LAYER={PT_BRIDGE_LAYER}/{N_LAYERS-1}")
print(f"param_wip (m={PARAM_NUM_PROTOS_EFF}):       R@1={_vm['PARAM+WIP_R@1']:.3f} | MRR={_vm['PARAM+WIP_MRR']:.3f} | MedRank_Vocab={_vm.get('PARAM+WIP_MedRankVocab', float('nan')):.0f} | γ_norm={_vm['gamma_norm']:.3f}")
print(f"proc_focus_wip (sem PARAM):   R@1={_cm['ProcFocus_R@1']:.3f} | MRR={_cm['ProcFocus_MRR']:.3f} | MedRank_Vocab={_cm.get('ProcFocus_MedRankVocab', float('nan')):.0f} | β_sem={_cm['beta_sem_star']:.2f} | η*={_cm['eta_star']:.2f}")
print("=" * 96)

_eval_ladder = ["combined", "param_wip", "proc_focus_wip"]
print("\n[1] Generalização (âncoras científicas inéditas: comparação entre os 4 modelos)")
for m_eval in _eval_ladder:
    if m_eval in set(dt_rand["método"]):
        print(line(f"Recall@K ({m_eval:16s} vs random)   ", dt_rand[(dt_rand["método"] == m_eval) & (dt_rand.metric == "Recall@K")]))
        print(line(f"Spearman_gold ({m_eval:11s} vs random)   ", dt_rand[(dt_rand["método"] == m_eval) & (dt_rand.metric == "Spearman_gold")]))
        print(line(f"Gap treino−teste Recall@K ({m_eval:14s}) ", gap[(gap.method == m_eval) & (gap.metric == "Recall@K")]))
print("--- Contrastes diretos no Exp. 1 (TESTE) ---")
for m_cmp in ["param_wip", "proc_focus_wip"]:
    if m_cmp in set(dt_comb["método"]):
        print(line(f"Recall@K ({m_cmp:16s} vs combined) ", dt_comb[(dt_comb["método"] == m_cmp) & (dt_comb.metric == "Recall@K")]))
        print(line(f"Spearman_gold ({m_cmp:11s} vs combined) ", dt_comb[(dt_comb["método"] == m_cmp) & (dt_comb.metric == "Spearman_gold")]))
if "proc_focus_wip" in set(dt_pw["método"]):
    print(line("Recall@K (proc_focus_wip  vs param_wip)", dt_pw[(dt_pw["método"] == "proc_focus_wip") & (dt_pw.metric == "Recall@K")]))
    print(line("Spearman_gold (proc_focus vs param_wip)", dt_pw[(dt_pw["método"] == "proc_focus_wip") & (dt_pw.metric == "Spearman_gold")]))

print("\n[2] Estabilidade entre seeds (Recall@K no teste)")
for m_eval in METHOD_ORDER:
    if m_eval in set(per_seed.method):
        r = per_seed[(per_seed["mode"] == "all_vary") & (per_seed.method == m_eval)]["Recall@K"]
        r2 = per_seed[(per_seed["mode"] == "split_fixed") & (per_seed.method == m_eval)]["Recall@K"]
        wr = f"{wins_vs_random.get(m_eval, float('nan')):.0%}" if m_eval != "random" else "ref."
        wc = f"{wins_vs_combined.get(m_eval, float('nan')):.0%}" if m_eval in wins_vs_combined else "—"
        print(f"  [{m_eval:15s}] std: all_vary={r.std():.3f} | split_fixed={r2.std():.3f} | wins_rand={wr} | wins_comb={wc} | Jaccard={jac.iloc[:, 0].get(m_eval, float('nan')):.3f}")

print("\n[3] Novos contextos, Uso Funcional e Posição no Vocabulário")
dnc = deltas_vs(D3[D3.split == "test_newctx"], ["split"], ["Recall@K"], base="random")
fn = DFF.pivot_table(index="method", values=["NLL", "Acc@1", "Prob_New", "Rank_Vocab", "Pct_Vocab"])
dn = pd.concat(dd, ignore_index=True)
if "random" in fn.index:
    print(f"  [random         ] NLL={fn.loc['random','NLL']:.3f} | Acc@1={fn.loc['random','Acc@1']:.3f} | Prob_New={fn.loc['random','Prob_New']:.4f} | Rank_Vocab={fn.loc['random','Rank_Vocab']:.0f}/{V_TOT} ({fn.loc['random','Pct_Vocab']:.1f}%)")
for m_eval in _eval_ladder:
    if m_eval in set(dnc["método"]):
        print(line(f"3a Recall@K ctx novos ({m_eval:15s} vs random)", dnc[dnc["método"] == m_eval]))
    if m_eval in fn.index:
        print(line(f"3b NLL ({m_eval:15s} − random)               ", dn[(dn["método"] == m_eval) & (dn["referência"] == "random") & (dn["metric"] == "NLL")]))
        print(f"  3b [{m_eval:15s}] NLL={fn.loc[m_eval,'NLL']:.3f} | Acc@1={fn.loc[m_eval,'Acc@1']:.3f} | Prob_New={fn.loc[m_eval,'Prob_New']:.4f} | Rank_Vocab={fn.loc[m_eval,'Rank_Vocab']:.0f}/{V_TOT} ({fn.loc[m_eval,'Pct_Vocab']:.1f}%)")

print(f"\n[4] Camadas: melhor em Exp. 4 ({LAYER_OBJECTIVE}) = {BEST_LAYER} | PARAM_LAYER = {PARAM_LAYER} | LAYER_MAIN = {LAYER_MAIN} | PT_BRIDGE_LAYER = {PT_BRIDGE_LAYER} | indistinguíveis: {indist}")

if "DF5" in globals():
    print("\n[5] Transferência Cross-Lingual Português (Qwen2.5) → Inglês (GPT-2)")
    p5 = DF5.groupby("method")[["Sim_Trad", "Rank_Vocab_EN", "Pct_Vocab_EN", "Acc1_Trad", "Rank_Vocab_Trad", "Acc1_Ctx", "NLL_Ctx"]].mean().round(3)
    display(p5.reindex([m for m in M5_ORDER if m in p5.index]))
    print("    Resumo por grupo (Rank_Vocab_EN | NLL_Ctx):")
    display(DF5.groupby(["group", "method"])[["Rank_Vocab_EN", "Pct_Vocab_EN", "NLL_Ctx"]].mean().round(2))

# --- integridade ---
cur = student.get_input_embeddings().weight[:ORIG_VOCAB].detach().cpu()
change = (cur - old_rows_snapshot).abs().max().item()
print(f"\nIntegridade: maior alteração nas linhas antigas do embedding = {change}")
assert change == 0.0, "Linhas antigas foram alteradas!"
assert sum(p.requires_grad for p in student.parameters()) == 0 and sum(p.requires_grad for p in teacher.parameters()) == 0
print("Parâmetros treináveis nos modelos: 0 (somente os vetores novos foram otimizados, fora do grafo do modelo).")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
DF.to_csv(str(OUTPUT_DIR / "exp123_trials.csv"), index=False)
DFL.to_csv(str(OUTPUT_DIR / "exp4_layers_trials.csv"), index=False)
DFF.to_csv(str(OUTPUT_DIR / "exp3b_functional.csv"), index=False)
if "DF5" in globals():
    DF5.to_csv(str(OUTPUT_DIR / "exp5_pt_en_translation.csv"), index=False)
s1.to_csv(str(OUTPUT_DIR / "exp1_summary.csv"), index=False); sl.to_csv(str(OUTPUT_DIR / "exp4_summary.csv"), index=False)
json.dump({
    **asdict(cfg), "layer_main": int(LAYER_MAIN), "param_layer": int(PARAM_LAYER),
    "pt_bridge_layer": int(PT_BRIDGE_LAYER), "best_layer": int(BEST_LAYER),
    "param_support_k": int(K_SHARED), "param_num_protos": int(PARAM_NUM_PROTOS_EFF),
    "param_val_metrics": _vm, "c_val_metrics": _cm,
    "top_k": TOP_K, "targets": TARGETS, "anchors": ANCHORS,
    "methods": METHOD_ORDER,
}, open(OUTPUT_DIR / "config.json", "w", encoding="utf-8"), indent=2)
print(f"Results saved to {OUTPUT_DIR}")


# ============================================================================
# SECTION: Teste de geração (qualitativo)
# Source notebook cell: 42
# ============================================================================

# [Modelos: random, combined, param_wip, proc_focus_wip | Função: Compara geração qualitativa lado a lado no GPT-2 injetando os IDs reais dos tokens novos]
@torch.inference_mode()
def decode_with_new_tokens(token_ids):
    new_map = {i: " " + w for i, w in zip(NEW_IDS, TARGETS)}
    parts, buf = [], []
    for i in token_ids:
        if i in new_map:
            if buf:
                parts.append(student_tok.decode(buf)); buf = []
            parts.append(new_map[i])
        else:
            buf.append(i)
    if buf:
        parts.append(student_tok.decode(buf))
    return "".join(parts)

@torch.inference_mode()
def gen(prompt_before, t_idx, prompt_after, n=30):
    ids_before = student_tok(prompt_before, add_special_tokens=False)["input_ids"] if prompt_before else []
    ids_after = student_tok(prompt_after, add_special_tokens=False)["input_ids"] if prompt_after else []
    ids = ids_before + [NEW_IDS[t_idx]] + ids_after
    x = torch.tensor([ids], device=DEVICE)
    out = student.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=n, do_sample=False, pad_token_id=PAD_ID)[0].tolist()
    return decode_with_new_tokens(out)

for m_gen in [m for m in ["random", "combined", "param_wip", "proc_focus_wip"] if m in VECTORS[("all_vary", 0)]]:
    print(f"=== Método: {m_gen} ===")
    set_new_rows(VECTORS[("all_vary", 0)][m_gen].to(DEVICE))
    for t in range(min(4, N_T)):
        print("-", gen("In science,", t, " refers to"), "\n")


# ============================================================================
# SECTION: Teste de geração (qualitativo)
# Source notebook cell: 43
# ============================================================================

# [Modelos: proc_focus_wip, param_wip, combined | Função: Gera definições estendidas no GPT-2 injetando diretamente o ID do token novo entre proc_focus_wip, param_wip e combined]
@torch.inference_mode()
def generate_injected(t_idx, prompt_before, prompt_after, max_new_tokens=55):
    """Gera texto injetando explicitamente o ID do novo token NEW_IDS[t_idx]."""
    ids_before = student_tok(prompt_before, add_special_tokens=False)["input_ids"] if prompt_before else []
    ids_after = student_tok(prompt_after, add_special_tokens=False)["input_ids"] if prompt_after else []
    ids = ids_before + [NEW_IDS[t_idx]] + ids_after
    x = torch.tensor([ids], device=DEVICE)
    out = student.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=max_new_tokens,
                           do_sample=False, pad_token_id=student_tok.eos_token_id, use_cache=True)[0].tolist()
    return decode_with_new_tokens(out).lstrip()

GENERATION_PROMPTS_SPLIT = {
    "photosynthesis": ("", " is the biological process in which"),
    "bioluminescence": ("", " is the production of light by"),
    "thermodynamics": ("", " studies the relationships among heat, work, temperature, and"),
    "electroencephalography": ("", " is a method used to record"),
}

_gen_cands = [m for m in ["proc_focus_wip", "param_wip", "combined"] if m in VECTORS[("all_vary", 0)]]
if not _gen_cands:
    _gen_cands = ["random"]
for gen_method in _gen_cands:
    set_new_rows(VECTORS[("all_vary", 0)][gen_method].to(DEVICE))
    print(f"\nGeração qualitativa com token novo injetado (NEW_IDS) usando [{gen_method}]:")
    for t_idx, w in enumerate(TARGETS[:min(8, N_T)] if len(_gen_cands) > 1 and gen_method != _gen_cands[0] else TARGETS):
        p_before, p_after = GENERATION_PROMPTS_SPLIT.get(w, ("In science,", " is a concept involving"))
        print(f"\n### {w} (token ID={NEW_IDS[t_idx]})")
        print(generate_injected(t_idx, p_before, p_after, max_new_tokens=55))
