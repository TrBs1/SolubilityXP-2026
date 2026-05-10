# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║            SolubilityXP  |  app.py  (ENHANCED PRE-FORMULATION EDITION)      ║
# ║            Expert Cheminformatics Dashboard                                 ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import joblib
import xgboost as xgb
import shap
import io
import base64
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import Descriptors, Draw
from rdkit.Chem.rdMolDescriptors import GetMorganFingerprintAsBitVect
from rdkit.ML.Descriptors import MoleculeDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

# ──────────────────────────────────────────────────────────────────────────────
# PATHS  ←  FIXED: dynamic relative paths, Linux/cloud compatible
# Place your model files inside a  models/  subfolder next to app.py:
#   your-repo/
#   ├── app.py
#   └── models/
#       ├── smart_pharm_model.json
#       └── smart_pharm_config.pkl
# ──────────────────────────────────────────────────────────────────────────────

_BASE_DIR   = Path(__file__).resolve().parent          # directory of app.py
_MODELS_DIR = _BASE_DIR / "models"                     # models/ subfolder

MODEL_PATH  = str(_MODELS_DIR / "smart_pharm_model.json")
CONFIG_PATH = str(_MODELS_DIR / "smart_pharm_config.pkl")

# ──────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ──────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title             = "SolubilityXP",
    page_icon              = "⬡",
    layout                 = "wide",
    initial_sidebar_state  = "expanded",
)

# ──────────────────────────────────────────────────────────────────────────────
# GLOBAL CSS
# ──────────────────────────────────────────────────────────────────────────────

st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Space+Mono:ital,wght@0,400;0,700;1,400&family=DM+Sans:wght@300;400;500;600&family=Orbitron:wght@600;900&display=swap');

  :root {
    --bg-primary:    #050d1a;
    --bg-secondary:  #091527;
    --bg-card:       #0d1f35;
    --accent-cyan:   #00e5ff;
    --accent-green:  #00ff9d;
    --accent-purple: #a855f7;
    --accent-amber:  #f59e0b;
    --text-primary:  #e2eaf4;
    --text-muted:    #6b8aad;
    --border:        rgba(0,229,255,0.15);
    --glow-cyan:     0 0 20px rgba(0,229,255,0.25);
  }

  html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: var(--bg-primary);
    color: var(--text-primary);
  }
  .stApp { background-color: var(--bg-primary); }

  section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #07111f 0%, #0a1a30 100%);
    border-right: 1px solid var(--border);
  }
  section[data-testid="stSidebar"] * { color: var(--text-primary) !important; }

  .stTextInput > div > div > input {
    background-color: #0a1929 !important;
    border: 1px solid var(--border) !important;
    border-radius: 6px !important;
    color: var(--accent-cyan) !important;
    font-family: 'Space Mono', monospace !important;
    font-size: 0.85rem !important;
  }
  .stTextInput > div > div > input:focus {
    border-color: var(--accent-cyan) !important;
    box-shadow: var(--glow-cyan) !important;
  }

  .stButton > button {
    background: linear-gradient(135deg, #00b4cc 0%, #0077a8 100%) !important;
    color: #ffffff !important;
    font-family: 'Space Mono', monospace !important;
    font-weight: 700 !important;
    font-size: 0.8rem !important;
    letter-spacing: 0.08em !important;
    border: none !important;
    border-radius: 6px !important;
    padding: 0.55rem 1.4rem !important;
    transition: all 0.2s ease !important;
    text-transform: uppercase !important;
  }
  .stButton > button:hover {
    background: linear-gradient(135deg, #00e5ff 0%, #009cc2 100%) !important;
    box-shadow: var(--glow-cyan) !important;
    transform: translateY(-1px) !important;
  }

  .streamlit-expanderHeader {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 6px !important;
    font-family: 'Space Mono', monospace !important;
    font-size: 0.75rem !important;
    color: var(--accent-cyan) !important;
  }

  .stAlert { border-radius: 8px !important; }
  hr { border-color: var(--border) !important; }

  ::-webkit-scrollbar { width: 5px; }
  ::-webkit-scrollbar-track { background: var(--bg-primary); }
  ::-webkit-scrollbar-thumb { background: #1a3a5c; border-radius: 10px; }

  .pharm-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.25rem 1.5rem;
    margin-bottom: 1rem;
  }
  .pharm-badge {
    display: inline-block;
    background: rgba(0,229,255,0.12);
    color: var(--accent-cyan);
    border: 1px solid rgba(0,229,255,0.3);
    border-radius: 4px;
    padding: 2px 8px;
    font-family: 'Space Mono', monospace;
    font-size: 0.68rem;
    letter-spacing: 0.06em;
    margin-right: 4px;
    margin-bottom: 4px;
  }
  .pharm-badge-green {
    background: rgba(0,255,157,0.10);
    color: var(--accent-green);
    border-color: rgba(0,255,157,0.3);
  }
  .pharm-badge-purple {
    background: rgba(168,85,247,0.10);
    color: var(--accent-purple);
    border-color: rgba(168,85,247,0.3);
  }
  .section-title {
    font-family: 'Space Mono', monospace;
    font-size: 0.7rem;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: var(--text-muted);
    margin-bottom: 0.5rem;
    border-left: 3px solid var(--accent-cyan);
    padding-left: 0.5rem;
  }

  /* ── Dynamic Feature Insight Cards ── */
  .dfi-card {
    background: linear-gradient(135deg, #091c30 0%, #0d2040 100%);
    border-radius: 10px;
    padding: 1rem 1.2rem;
    margin-bottom: 0.75rem;
    position: relative;
    overflow: hidden;
  }
  .dfi-card::before {
    content: '';
    position: absolute;
    left: 0; top: 0; bottom: 0;
    width: 3px;
  }
  .dfi-card-pos { border: 1px solid rgba(0,229,255,0.22); }
  .dfi-card-neg { border: 1px solid rgba(168,85,247,0.22); }
  .dfi-card-pos::before { background: #00e5ff; }
  .dfi-card-neg::before { background: #a855f7; }
  .dfi-rank {
    font-family: 'Orbitron', monospace;
    font-size: 0.6rem;
    color: #2a4a6a;
    letter-spacing: 0.1em;
  }
  .dfi-feature-name {
    font-family: 'Space Mono', monospace;
    font-size: 0.78rem;
    font-weight: 700;
    color: #e2eaf4;
    margin-bottom: 0.15rem;
  }
  .dfi-full-name {
    font-size: 0.68rem;
    color: #6b8aad;
    margin-bottom: 0.5rem;
    font-style: italic;
  }
  .dfi-definition {
    font-size: 0.74rem;
    color: #8aa2c0;
    line-height: 1.75;
    margin-bottom: 0.5rem;
  }
  .dfi-impact-pos {
    font-size: 0.72rem;
    color: #00e5ff;
    background: rgba(0,229,255,0.08);
    border: 1px solid rgba(0,229,255,0.2);
    border-radius: 5px;
    padding: 0.3rem 0.6rem;
    line-height: 1.6;
  }
  .dfi-impact-neg {
    font-size: 0.72rem;
    color: #a855f7;
    background: rgba(168,85,247,0.08);
    border: 1px solid rgba(168,85,247,0.2);
    border-radius: 5px;
    padding: 0.3rem 0.6rem;
    line-height: 1.6;
  }
  .dfi-meta {
    display: flex;
    gap: 0.6rem;
    margin-top: 0.45rem;
    align-items: center;
    flex-wrap: wrap;
  }
  .dfi-chip {
    font-family: 'Space Mono', monospace;
    font-size: 0.6rem;
    padding: 2px 7px;
    border-radius: 3px;
    letter-spacing: 0.05em;
  }
  .dfi-chip-cat {
    background: rgba(245,158,11,0.1);
    color: #f59e0b;
    border: 1px solid rgba(245,158,11,0.25);
  }
  .dfi-chip-val {
    background: rgba(0,255,157,0.08);
    color: #00ff9d;
    border: 1px solid rgba(0,255,157,0.2);
  }
  .dfi-chip-shap {
    font-family: 'Space Mono', monospace;
    font-size: 0.6rem;
    padding: 2px 7px;
    border-radius: 3px;
    letter-spacing: 0.05em;
  }
  .dfi-chip-shap-pos {
    background: rgba(0,229,255,0.1);
    color: #00e5ff;
    border: 1px solid rgba(0,229,255,0.25);
  }
  .dfi-chip-shap-neg {
    background: rgba(168,85,247,0.1);
    color: #a855f7;
    border: 1px solid rgba(168,85,247,0.25);
  }

  /* ── Disclaimer box ── */
  .disclaimer-box {
    background: linear-gradient(135deg, #1a0f00 0%, #1f1200 100%);
    border: 1px solid rgba(245,158,11,0.40);
    border-left: 4px solid #f59e0b;
    border-radius: 10px;
    padding: 1.1rem 1.4rem;
    margin-top: 2.5rem;
    margin-bottom: 0.5rem;
  }
  .disclaimer-title {
    font-family: 'Space Mono', monospace;
    font-size: 0.68rem;
    letter-spacing: 0.16em;
    text-transform: uppercase;
    color: #f59e0b;
    margin-bottom: 0.6rem;
    display: flex;
    align-items: center;
    gap: 0.4rem;
  }
  .disclaimer-body {
    font-size: 0.76rem;
    color: #c8a86b;
    line-height: 1.85;
  }
  .disclaimer-body b { color: #f59e0b; }
</style>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────────────────────────────────────
# ASSET LOADING
# ──────────────────────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Loading XGBoost model ...")
def load_model(path: str) -> xgb.XGBRegressor:
    model = xgb.XGBRegressor()
    model.load_model(path)
    return model

@st.cache_resource(show_spinner="Loading feature configuration ...")
def load_config(path: str) -> dict:
    return joblib.load(path)

@st.cache_resource(show_spinner="Initialising SHAP explainer ...")
def build_explainer(_model: xgb.XGBRegressor) -> shap.TreeExplainer:
    return shap.TreeExplainer(_model)

def load_assets():
    missing = []
    if not Path(MODEL_PATH).exists():
        missing.append(MODEL_PATH)
    if not Path(CONFIG_PATH).exists():
        missing.append(CONFIG_PATH)
    if missing:
        st.error(
            "**Asset files not found.** Please verify the following paths exist:\n\n"
            + "\n".join(f"- `{p}`" for p in missing)
        )
        st.stop()
    return load_model(MODEL_PATH), load_config(CONFIG_PATH)

# ──────────────────────────────────────────────────────────────────────────────
# CHEMISTRY PIPELINE
# ──────────────────────────────────────────────────────────────────────────────

def standardize_smiles(smiles: str):
    """Returns (mol, canonical_smiles) or (None, error_string)."""
    try:
        mol = Chem.MolFromSmiles(smiles.strip())
        if mol is None:
            return None, "RDKit could not parse the SMILES string."
        mol = rdMolStandardize.LargestFragmentChooser().choose(mol)
        mol = rdMolStandardize.Normalizer().normalize(mol)
        mol = rdMolStandardize.TautomerEnumerator().Canonicalize(mol)
        if mol is None:
            return None, "Standardization returned an empty molecule."
        Chem.SanitizeMol(mol)
        return mol, Chem.MolToSmiles(mol, isomericSmiles=True)
    except Exception as exc:
        return None, str(exc)

def compute_morgan_fingerprint(mol, radius=2, n_bits=2048) -> pd.Series:
    from rdkit.DataStructs import ConvertToNumpyArray
    fp  = GetMorganFingerprintAsBitVect(mol, radius=radius, nBits=n_bits)
    arr = np.zeros(n_bits, dtype=np.int8)
    ConvertToNumpyArray(fp, arr)
    return pd.Series(arr, index=[f"Morgan_r{radius}_{i}" for i in range(n_bits)])

def compute_rdkit_descriptors(mol) -> pd.Series:
    names = [n for n, _ in Descriptors.descList]
    calc  = MoleculeDescriptors.MolecularDescriptorCalculator(names)
    return pd.Series(calc.CalcDescriptors(mol), index=names)

def extract_features(mol, config: dict) -> pd.DataFrame:
    combined     = pd.concat([compute_morgan_fingerprint(mol),
                              compute_rdkit_descriptors(mol)])
    row_df       = combined.to_frame().T
    feature_cols = config["features"]
    medians_dict = config["medians"]
    row_df       = row_df.reindex(columns=feature_cols)
    for col in feature_cols:
        if col not in row_df.columns or pd.isna(row_df[col].iloc[0]):
            row_df[col] = medians_dict.get(col, 0.0)
    row_df.replace([np.inf, -np.inf], np.nan, inplace=True)
    row_df.fillna(value=medians_dict, inplace=True)
    row_df.fillna(0.0, inplace=True)
    return row_df

def predict_logs(model, feature_df) -> float:
    return float(model.predict(feature_df)[0])

# ──────────────────────────────────────────────────────────────────────────────
# SOLUBILITY CLASSIFICATION  (SCIENTIFIC, PRE-FORMULATION ORIENTED)
# ──────────────────────────────────────────────────────────────────────────────

PRE_FORMULATION_NOTES = {
    "Highly Soluble": (
        "Aqueous solubility typically not a limiting factor for oral absorption; "
        "focus on permeability and stability rather than solubility enhancement."
    ),
    "Freely Soluble": (
        "Generally adequate for conventional IR tablets and capsules; "
        "simple wet-granulation or direct compression usually sufficient."
    ),
    "Slightly Soluble": (
        "Solubility may start to limit bioavailability at higher doses; consider "
        "pH adjustment, cosolvents, or solid dispersion depending on dose strength."
    ),
    "Poorly Soluble": (
        "Solubility is likely the key barrier to absorption (BCS II/IV-like); "
        "evaluate solid dispersions, particle-size reduction, lipid systems, "
        "or salt formation."
    ),
    "Practically Insoluble": (
        "Very low aqueous solubility; advanced enabling technologies (amorphous "
        "systems, nano-carriers, or prodrugs) are usually required."
    ),
}

def solubility_category_from_mgml(sol_mg_ml: float) -> tuple[str, str]:
    if sol_mg_ml >= 100:
        return "Highly Soluble", "#00ff9d"
    if sol_mg_ml >= 10:
        return "Freely Soluble", "#00e5ff"
    if sol_mg_ml >= 1:
        return "Slightly Soluble", "#f59e0b"
    if sol_mg_ml >= 0.01:
        return "Poorly Soluble", "#f97316"
    return "Practically Insoluble", "#ef4444"

def solubility_category_from_logs(logs: float) -> tuple[str, str]:
    if logs >= -0.5:
        return "Highly Soluble", "#00ff9d"
    if logs >= -1.5:
        return "Freely Soluble", "#00e5ff"
    if logs >= -2.5:
        return "Slightly Soluble", "#f59e0b"
    if logs >= -4.5:
        return "Poorly Soluble", "#f97316"
    return "Practically Insoluble", "#ef4444"

# ──────────────────────────────────────────────────────────────────────────────
# RDKIT-CERTIFIED DESCRIPTOR DICTIONARY
# ──────────────────────────────────────────────────────────────────────────────
# Sources: RDKit documentation, Wildman & Crippen (1999), Labute (2000),
#          Ertl (2000), Hall & Kier (1991), Bertz (1981), Randić (1975).

DESCRIPTOR_DEFINITIONS: dict[str, dict] = {

    # ── Lipophilicity ────────────────────────────────────────────────────────
    "MolLogP": {
        "symbol": "🧪",
        "full_name": "Wildman–Crippen LogP",
        "definition": (
            "Octanol-water partition coefficient estimated via the Wildman–Crippen "
            "atom-contribution method. The most powerful single predictor of "
            "solubility: every unit increase typically decreases LogS by ~0.6–0.7 units. "
            "Values above 3 strongly signal poor aqueous solubility."
        ),
        "unit": "dimensionless",
        "category": "Lipophilicity",
    },

    # ── Molecular Size ───────────────────────────────────────────────────────
    "MolWt": {
        "symbol": "⚖️",
        "full_name": "Molecular Weight",
        "definition": (
            "Sum of atomic masses of all atoms including hydrogens. Larger molecules "
            "have stronger van der Waals crystal forces, raising lattice energy and "
            "typically reducing aqueous solubility."
        ),
        "unit": "g/mol",
        "category": "Molecular Size",
    },
    "ExactMolWt": {
        "symbol": "⚖️",
        "full_name": "Exact Monoisotopic Molecular Weight",
        "definition": (
            "Molecular weight calculated using the most abundant isotope of each "
            "element. Effectively a precise variant of MolWt; has the same "
            "qualitative relationship with solubility."
        ),
        "unit": "g/mol",
        "category": "Molecular Size",
    },
    "HeavyAtomCount": {
        "symbol": "⚖️",
        "full_name": "Heavy Atom Count",
        "definition": (
            "Number of non-hydrogen atoms. Directly encodes molecular size; "
            "larger scaffolds tend to pack more tightly in the crystal lattice, "
            "increasing lattice energy and reducing solubility."
        ),
        "unit": "count",
        "category": "Molecular Size",
    },
    "HeavyAtomMolWt": {
        "symbol": "⚖️",
        "full_name": "Average Heavy-Atom Molecular Weight",
        "definition": (
            "Mean atomic mass contributed by non-hydrogen atoms. Reflects the "
            "elemental composition density of the heavy-atom scaffold."
        ),
        "unit": "g/mol",
        "category": "Molecular Size",
    },
    "NumValenceElectrons": {
        "symbol": "⚡",
        "full_name": "Total Valence Electron Count",
        "definition": (
            "Sum of valence electrons across all atoms. Encodes overall electronic "
            "richness and implicit molecular size/polarity simultaneously."
        ),
        "unit": "count",
        "category": "Electronic",
    },

    # ── Polarity / Hydrogen Bonding ──────────────────────────────────────────
    "TPSA": {
        "symbol": "🔬",
        "full_name": "Topological Polar Surface Area (Ertl)",
        "definition": (
            "Sum of surface contributions of polar atoms (O, N and their H), "
            "calculated with Ertl fragment tables (2000). TPSA > 140 Å² typically "
            "limits membrane permeability; higher TPSA generally improves aqueous "
            "solvation and solubility."
        ),
        "unit": "Å²",
        "category": "Polarity",
    },
    "NumHDonors": {
        "symbol": "🔬",
        "full_name": "Hydrogen Bond Donor Count",
        "definition": (
            "Count of NH and OH groups (Lipinski definition). Donors form "
            "favorable H-bonds with water, improving solvation and solubility; "
            "each NH/OH typically raises LogS by ~0.3 units."
        ),
        "unit": "count",
        "category": "H-Bonding",
    },
    "NumHAcceptors": {
        "symbol": "🔬",
        "full_name": "Hydrogen Bond Acceptor Count",
        "definition": (
            "Count of N and O atoms capable of accepting a hydrogen bond. "
            "Increases the hydrophilic character of the molecule and its "
            "capacity to solvate in water."
        ),
        "unit": "count",
        "category": "H-Bonding",
    },
    "NHOHCount": {
        "symbol": "🔬",
        "full_name": "NH + OH Atom Count",
        "definition": (
            "Total count of nitrogen–hydrogen and oxygen–hydrogen groups. A "
            "direct measure of the hydrogen-bonding donor capacity; strongly "
            "correlated with aqueous solubility."
        ),
        "unit": "count",
        "category": "H-Bonding",
    },
    "NOCount": {
        "symbol": "🔬",
        "full_name": "N + O Atom Count",
        "definition": (
            "Count of nitrogen and oxygen atoms regardless of bonding. "
            "Encodes the polar-heteroatom content; higher values favour "
            "water–molecule interactions."
        ),
        "unit": "count",
        "category": "Polarity",
    },
    "NumHeteroatoms": {
        "symbol": "🧬",
        "full_name": "Heteroatom Count",
        "definition": (
            "Count of all non-C, non-H atoms (N, O, S, halogens, P …). "
            "Halogens increase lipophilicity; N and O increase polarity. "
            "The net effect on solubility depends on heteroatom identity."
        ),
        "unit": "count",
        "category": "Atom Counts",
    },

    # ── Flexibility ──────────────────────────────────────────────────────────
    "NumRotatableBonds": {
        "symbol": "🔗",
        "full_name": "Rotatable Bond Count",
        "definition": (
            "Non-terminal, non-ring single bonds free to rotate. Higher flexibility "
            "generally lowers melting point (reduces crystal-packing efficiency), "
            "which can improve thermodynamic solubility."
        ),
        "unit": "count",
        "category": "Flexibility",
    },

    # ── Ring System ──────────────────────────────────────────────────────────
    "RingCount": {
        "symbol": "⬡",
        "full_name": "Total Ring Count (SSSR)",
        "definition": (
            "Number of rings in the Smallest Set of Smallest Rings. More rings "
            "increase planarity and π-π crystal packing, raising lattice energy "
            "and typically reducing solubility."
        ),
        "unit": "count",
        "category": "Ring System",
    },
    "NumAromaticRings": {
        "symbol": "⬡",
        "full_name": "Aromatic Ring Count",
        "definition": (
            "Rings satisfying Hückel aromaticity. Aromatic systems strongly promote "
            "π-stacking interactions in the crystal lattice, which is one of the "
            "largest structural determinants of poor aqueous solubility."
        ),
        "unit": "count",
        "category": "Ring System",
    },
    "NumAliphaticRings": {
        "symbol": "⬡",
        "full_name": "Aliphatic Ring Count",
        "definition": (
            "Count of saturated or partially unsaturated ring systems. Aliphatic "
            "rings add rigidity without the full hydrophobic contribution of "
            "aromatic rings; effect on solubility is generally milder."
        ),
        "unit": "count",
        "category": "Ring System",
    },
    "NumAromaticCarbocycles": {
        "symbol": "⬡",
        "full_name": "Aromatic Carbocycle Count",
        "definition": (
            "Aromatic rings composed exclusively of carbon (benzene, naphthalene, "
            "etc.). Pure carbocyclic aromaticity maximises hydrophobicity and "
            "crystal packing, strongly driving down solubility."
        ),
        "unit": "count",
        "category": "Ring System",
    },
    "NumAromaticHeterocycles": {
        "symbol": "⬡",
        "full_name": "Aromatic Heterocycle Count",
        "definition": (
            "Aromatic rings containing at least one N, O or S. Heteroaromatic "
            "rings are more polar than carbocyclic aromatics and exert a smaller "
            "negative effect on solubility."
        ),
        "unit": "count",
        "category": "Ring System",
    },
    "NumSaturatedRings": {
        "symbol": "⬡",
        "full_name": "Saturated Ring Count",
        "definition": (
            "Fully saturated ring systems (cyclohexane-type). Saturated rings "
            "contribute less to crystal packing than aromatics, and higher sp³ "
            "character is associated with improved solubility."
        ),
        "unit": "count",
        "category": "Ring System",
    },

    # ── 3D / sp³ Character ───────────────────────────────────────────────────
    "FractionCSP3": {
        "symbol": "🧬",
        "full_name": "Fraction of sp³ Carbons (Fsp³)",
        "definition": (
            "'Escape from flatland' metric (Lovering 2009). Ratio of sp³-hybridised "
            "carbons to total carbon count. Higher Fsp³ reduces molecular planarity "
            "and crystal-packing efficiency, typically improving aqueous solubility. "
            "Values > 0.47 are associated with improved clinical success rates."
        ),
        "unit": "0 – 1",
        "category": "3D Character",
    },

    # ── Complexity ───────────────────────────────────────────────────────────
    "BertzCT": {
        "symbol": "📐",
        "full_name": "Bertz Complexity Index",
        "definition": (
            "Shannon-entropy-based topological complexity index (Bertz 1981). "
            "Encodes the information content of the molecular graph; higher values "
            "indicate more complex scaffolds that often exhibit tighter crystal "
            "packing and lower aqueous solubility."
        ),
        "unit": "dimensionless",
        "category": "Complexity",
    },
    "Ipc": {
        "symbol": "📐",
        "full_name": "Information Content of the Characteristic Polynomial (Ipc)",
        "definition": (
            "Graph-theoretical information content of the adjacency matrix "
            "eigenvalue spectrum. Reflects topological symmetry and complexity; "
            "highly symmetric molecules tend to have higher melting points and "
            "lower solubility."
        ),
        "unit": "dimensionless",
        "category": "Complexity",
    },

    # ── Refractivity / Surface ───────────────────────────────────────────────
    "MolMR": {
        "symbol": "🔭",
        "full_name": "Wildman–Crippen Molar Refractivity",
        "definition": (
            "Atom-contribution estimate of molar refractivity (Wildman & Crippen 1999). "
            "Encodes molecular volume and electronic polarizability together. "
            "Higher MR indicates more polarisable, typically more lipophilic "
            "molecules with lower solubility."
        ),
        "unit": "dimensionless",
        "category": "Polarizability",
    },
    "LabuteASA": {
        "symbol": "📏",
        "full_name": "Labute Approximate Surface Area",
        "definition": (
            "Accessible surface area estimated via atom contributions (Labute 2000). "
            "Larger ASA correlates with stronger solvation free energy requirements; "
            "combined with lipophilicity, high LabuteASA often signals poor solubility."
        ),
        "unit": "Å²",
        "category": "Surface Area",
    },

    # ── VSA / Charge-VSA ─────────────────────────────────────────────────────
    "PEOE_VSA1": {
        "symbol": "📏",
        "full_name": "PEOE Charge–VSA Bin 1 (most negative)",
        "definition": (
            "Contribution of atoms with PEOE partial charge in bin 1 (most negative) "
            "to van der Waals surface area. Reflects electronegative surface area; "
            "higher values often associate with greater hydrophilicity."
        ),
        "unit": "Å²",
        "category": "Charge–VSA",
    },
    "PEOE_VSA2": {"symbol": "📏", "full_name": "PEOE Charge–VSA Bin 2",
                  "definition": "VSA contribution of atoms in PEOE charge bin 2 (moderately negative). Part of the charged-surface decomposition of the molecular surface.",
                  "unit": "Å²", "category": "Charge–VSA"},
    "PEOE_VSA3": {"symbol": "📏", "full_name": "PEOE Charge–VSA Bin 3",
                  "definition": "VSA contribution of atoms in PEOE charge bin 3 (slightly negative).",
                  "unit": "Å²", "category": "Charge–VSA"},
    "PEOE_VSA4": {"symbol": "📏", "full_name": "PEOE Charge–VSA Bin 4",
                  "definition": "VSA contribution of atoms in PEOE charge bin 4 (near neutral, negative side).",
                  "unit": "Å²", "category": "Charge–VSA"},
    "PEOE_VSA5": {"symbol": "📏", "full_name": "PEOE Charge–VSA Bin 5",
                  "definition": "VSA contribution of atoms in PEOE charge bin 5 (near neutral, positive side).",
                  "unit": "Å²", "category": "Charge–VSA"},
    "PEOE_VSA6": {"symbol": "📏", "full_name": "PEOE Charge–VSA Bin 6",
                  "definition": "VSA contribution of atoms in PEOE charge bin 6 (slightly positive).",
                  "unit": "Å²", "category": "Charge–VSA"},
    "PEOE_VSA7": {"symbol": "📏", "full_name": "PEOE Charge–VSA Bin 7",
                  "definition": "VSA contribution of atoms in PEOE charge bin 7 (moderately positive).",
                  "unit": "Å²", "category": "Charge–VSA"},
    "PEOE_VSA8": {"symbol": "📏", "full_name": "PEOE Charge–VSA Bin 8 (most positive)",
                  "definition": "VSA contribution of atoms in PEOE charge bin 8 (most positive). High values indicate a large, positively charged molecular surface.",
                  "unit": "Å²", "category": "Charge–VSA"},
    "SlogP_VSA1": {"symbol": "📏", "full_name": "SlogP–VSA Bin 1 (most hydrophilic)",
                   "definition": "Labute SlogP contribution to VSA in the most hydrophilic bin (logP < −0.4). Encodes the portion of surface that is highly polar.",
                   "unit": "Å²", "category": "LogP–VSA"},
    "SlogP_VSA2": {"symbol": "📏", "full_name": "SlogP–VSA Bin 2",
                   "definition": "Labute SlogP contribution to VSA in logP bin 2 (−0.4 to 0.0).",
                   "unit": "Å²", "category": "LogP–VSA"},
    "SlogP_VSA3": {"symbol": "📏", "full_name": "SlogP–VSA Bin 3",
                   "definition": "Labute SlogP contribution to VSA in logP bin 3 (0.0 to 0.4).",
                   "unit": "Å²", "category": "LogP–VSA"},
    "SlogP_VSA4": {"symbol": "📏", "full_name": "SlogP–VSA Bin 4",
                   "definition": "Labute SlogP contribution to VSA in logP bin 4 (0.4 to 0.8).",
                   "unit": "Å²", "category": "LogP–VSA"},
    "SlogP_VSA5": {"symbol": "📏", "full_name": "SlogP–VSA Bin 5",
                   "definition": "Labute SlogP contribution to VSA in logP bin 5 (0.8 to 1.2).",
                   "unit": "Å²", "category": "LogP–VSA"},
    "SlogP_VSA6": {"symbol": "📏", "full_name": "SlogP–VSA Bin 6",
                   "definition": "Labute SlogP contribution to VSA in logP bin 6 (1.2 to 1.6).",
                   "unit": "Å²", "category": "LogP–VSA"},
    "SlogP_VSA7": {"symbol": "📏", "full_name": "SlogP–VSA Bin 7",
                   "definition": "Labute SlogP contribution to VSA in logP bin 7 (1.6 to 2.0).",
                   "unit": "Å²", "category": "LogP–VSA"},
    "SlogP_VSA8": {"symbol": "📏", "full_name": "SlogP–VSA Bin 8 (most hydrophobic)",
                   "definition": "Labute SlogP contribution to VSA in the most hydrophobic bin (logP > 2.0). High values strongly signal lipophilic surface area that repels water.",
                   "unit": "Å²", "category": "LogP–VSA"},
    "SMR_VSA1": {"symbol": "📏", "full_name": "SMR–VSA Bin 1",
                 "definition": "Molar refractivity contribution to VSA in refractivity bin 1. Low refractivity atoms have small, polarisable contributions.",
                 "unit": "Å²", "category": "MR–VSA"},
    "SMR_VSA2": {"symbol": "📏", "full_name": "SMR–VSA Bin 2",
                 "definition": "Molar refractivity contribution to VSA in refractivity bin 2.",
                 "unit": "Å²", "category": "MR–VSA"},
    "SMR_VSA3": {"symbol": "📏", "full_name": "SMR–VSA Bin 3",
                 "definition": "Molar refractivity contribution to VSA in refractivity bin 3.",
                 "unit": "Å²", "category": "MR–VSA"},
    "SMR_VSA4": {"symbol": "📏", "full_name": "SMR–VSA Bin 4",
                 "definition": "Molar refractivity contribution to VSA in refractivity bin 4.",
                 "unit": "Å²", "category": "MR–VSA"},
    "SMR_VSA5": {"symbol": "📏", "full_name": "SMR–VSA Bin 5",
                 "definition": "Molar refractivity contribution to VSA in refractivity bin 5.",
                 "unit": "Å²", "category": "MR–VSA"},

    # ── Topological Connectivity Indices ─────────────────────────────────────
    "Chi0": {
        "symbol": "📊",
        "full_name": "Zeroth-Order Connectivity Index (χ⁰)",
        "definition": (
            "Randić-type index summing 1/√δᵢ over all atoms, where δᵢ is the "
            "vertex degree. Correlates with molecular size and surface area."
        ),
        "unit": "dimensionless",
        "category": "Topological Index",
    },
    "Chi1": {
        "symbol": "📊",
        "full_name": "First-Order Connectivity Index (χ¹)",
        "definition": (
            "Randić (1975) bond-level connectivity index: sum of 1/√(δᵢδⱼ) over "
            "all bonds. Encodes branching patterns; correlates with boiling point "
            "and lipophilicity."
        ),
        "unit": "dimensionless",
        "category": "Topological Index",
    },
    "Chi0v": {
        "symbol": "📊",
        "full_name": "Zeroth-Order Valence Connectivity Index (χ⁰ᵥ)",
        "definition": (
            "Valence-corrected version of χ⁰ using atomic valence instead of "
            "vertex degree. Incorporates heteroatom electronic character."
        ),
        "unit": "dimensionless",
        "category": "Topological Index",
    },
    "Chi1v": {
        "symbol": "📊",
        "full_name": "First-Order Valence Connectivity Index (χ¹ᵥ)",
        "definition": (
            "Valence-corrected first-order connectivity index. Encodes combined "
            "atomic valences along each bond, reflecting bond polarity patterns."
        ),
        "unit": "dimensionless",
        "category": "Topological Index",
    },
    "Chi2v": {"symbol": "📊", "full_name": "Second-Order Valence Connectivity Index (χ²ᵥ)",
              "definition": "Path-2 valence connectivity: sum over all two-bond paths weighted by valence. Encodes local branching at two-bond depth.",
              "unit": "dimensionless", "category": "Topological Index"},
    "Chi3v": {"symbol": "📊", "full_name": "Third-Order Valence Connectivity Index (χ³ᵥ)",
              "definition": "Path-3 valence connectivity. Encodes three-bond paths and medium-range topology.",
              "unit": "dimensionless", "category": "Topological Index"},
    "Chi4v": {"symbol": "📊", "full_name": "Fourth-Order Valence Connectivity Index (χ⁴ᵥ)",
              "definition": "Path-4 valence connectivity. Captures longer-range topological patterns.",
              "unit": "dimensionless", "category": "Topological Index"},
    "Chi0n": {"symbol": "📊", "full_name": "Zeroth-Order Normalized Connectivity Index",
              "definition": "Normalized χ⁰ using intrinsic state. Less size-dependent than the raw index.",
              "unit": "dimensionless", "category": "Topological Index"},
    "Chi1n": {"symbol": "📊", "full_name": "First-Order Normalized Connectivity Index",
              "definition": "Normalized χ¹ using intrinsic state values.",
              "unit": "dimensionless", "category": "Topological Index"},
    "Chi2n": {"symbol": "📊", "full_name": "Second-Order Normalized Connectivity Index",
              "definition": "Normalized χ² using intrinsic state values.",
              "unit": "dimensionless", "category": "Topological Index"},
    "Chi3n": {"symbol": "📊", "full_name": "Third-Order Normalized Connectivity Index",
              "definition": "Normalized χ³ using intrinsic state values.",
              "unit": "dimensionless", "category": "Topological Index"},
    "Chi4n": {"symbol": "📊", "full_name": "Fourth-Order Normalized Connectivity Index",
              "definition": "Normalized χ⁴ using intrinsic state values.",
              "unit": "dimensionless", "category": "Topological Index"},

    # ── Kappa Shape Indices ──────────────────────────────────────────────────
    "Kappa1": {
        "symbol": "📐",
        "full_name": "First Kappa Shape Index (κ₁)",
        "definition": (
            "Hall & Kier (1991) index comparing the molecular graph to a linear "
            "reference. High κ₁ = extended/flexible; low κ₁ = star-shaped. "
            "Encodes overall molecular extension."
        ),
        "unit": "dimensionless",
        "category": "Shape Index",
    },
    "Kappa2": {
        "symbol": "📐",
        "full_name": "Second Kappa Shape Index (κ₂)",
        "definition": (
            "Compares the molecular graph to a star-shaped reference. Encodes "
            "degree of branching; highly branched molecules have low κ₂."
        ),
        "unit": "dimensionless",
        "category": "Shape Index",
    },
    "Kappa3": {
        "symbol": "📐",
        "full_name": "Third Kappa Shape Index (κ₃)",
        "definition": (
            "Encodes centricity vs. linearity of the molecular topology. "
            "Sensitive to the arrangement of atoms around the molecular centroid."
        ),
        "unit": "dimensionless",
        "category": "Shape Index",
    },
    "HallKierAlpha": {
        "symbol": "📐",
        "full_name": "Hall–Kier Alpha Correction (α)",
        "definition": (
            "Correction term for Kappa indices that accounts for heteroatom "
            "identity and hybridisation. Applied as κ + α to give κ_alpha. "
            "Improves descriptor sensitivity to electronic variation."
        ),
        "unit": "dimensionless",
        "category": "Shape Index",
    },

    # ── Electrotopological State (E-State) ───────────────────────────────────
    "MaxEStateIndex": {
        "symbol": "⚡",
        "full_name": "Maximum E-State Atomic Index",
        "definition": (
            "Highest per-atom electrotopological state value (Kier & Hall). "
            "Reflects the most electron-rich atomic environment; high values "
            "indicate strongly electron-donating atoms (e.g., N lone pairs)."
        ),
        "unit": "dimensionless",
        "category": "Electrotopological",
    },
    "MinEStateIndex": {
        "symbol": "⚡",
        "full_name": "Minimum E-State Atomic Index",
        "definition": (
            "Lowest per-atom electrotopological state value. Low (negative) values "
            "indicate strongly electron-withdrawing atomic environments (e.g., "
            "halogenated or carbonyl carbons)."
        ),
        "unit": "dimensionless",
        "category": "Electrotopological",
    },
    "MaxAbsEStateIndex": {
        "symbol": "⚡",
        "full_name": "Maximum |E-State| Index",
        "definition": (
            "Absolute maximum E-State value; captures the most extreme electronic "
            "environment regardless of sign. Encodes the presence of highly "
            "polarised atoms in the molecule."
        ),
        "unit": "dimensionless",
        "category": "Electrotopological",
    },
    "MinAbsEStateIndex": {
        "symbol": "⚡",
        "full_name": "Minimum |E-State| Index",
        "definition": (
            "Absolute minimum E-State value. In conjunction with MaxAbsEStateIndex, "
            "characterises the electronic range across atomic environments."
        ),
        "unit": "dimensionless",
        "category": "Electrotopological",
    },
}

# ──────────────────────────────────────────────────────────────────────────────
# DYNAMIC FEATURE INSIGHT LOGIC
# ──────────────────────────────────────────────────────────────────────────────

def _is_morgan_bit(name: str) -> bool:
    """True if the feature name is a Morgan fingerprint bit."""
    return name.startswith("Morgan_r")

def _get_morgan_bit_index(name: str) -> str:
    """Extract the bit index from a Morgan feature name like 'Morgan_r2_1024'."""
    parts = name.split("_")
    return parts[-1] if len(parts) >= 3 else "?"

def _build_insight_html(
    rank: int,
    feat_name: str,
    feat_value: float,
    shap_value: float,
) -> str:
    """
    Build a single styled HTML card for one SHAP feature insight.
    Returns an HTML string ready for st.markdown(..., unsafe_allow_html=True).
    """
    is_positive  = shap_value >= 0
    card_class   = "dfi-card-pos" if is_positive else "dfi-card-neg"
    impact_class = "dfi-impact-pos" if is_positive else "dfi-impact-neg"
    arrow        = "▲" if is_positive else "▼"
    direction    = "increasing" if is_positive else "decreasing"
    dir_color    = "#00e5ff" if is_positive else "#a855f7"
    shap_chip_cls = "dfi-chip-shap-pos" if is_positive else "dfi-chip-shap-neg"

    # ── Morgan bit ────────────────────────────────────────────────────────────
    if _is_morgan_bit(feat_name):
        bit_idx  = _get_morgan_bit_index(feat_name)
        symbol   = "🧬"
        full_name = f"Morgan Fingerprint Bit {bit_idx} (radius 2)"
        definition = (
            "A <b>Specific Molecular Fragment</b>: this Morgan bit encodes the "
            "presence of a particular circular chemical environment (radius = 2 bonds) "
            "centred on one or more atoms. It represents a localized structural pattern "
            "— such as a substituted aromatic ring, a heteroatom neighbourhood, or a "
            "specific branching arrangement — that the XGBoost model learned as a "
            "significant solubility driver during training."
        )
        category = "Structural Fragment"
        unit     = "binary (0 / 1)"
        feat_display = f"{int(feat_value)}"
        impact_text = (
            f"{arrow} This structural fragment <b>is present</b> in the molecule and "
            f"is currently <b style='color:{dir_color};'>{direction}</b> the predicted "
            f"solubility. Its localized chemical environment was identified by the model "
            f"as a key driver for this prediction."
        )

    # ── Named RDKit descriptor ────────────────────────────────────────────────
    else:
        info     = DESCRIPTOR_DEFINITIONS.get(feat_name, None)
        if info:
            symbol    = info["symbol"]
            full_name = info["full_name"]
            definition = info["definition"]
            category  = info["category"]
            unit      = info.get("unit", "—")
        else:
            # Graceful fallback for descriptors not in the dictionary
            symbol    = "🔬"
            full_name = feat_name
            definition = (
                "An RDKit molecular descriptor contributing to the predicted solubility. "
                "Consult the RDKit documentation for a precise mathematical definition."
            )
            category  = "RDKit Descriptor"
            unit      = "—"

        feat_display = f"{feat_value:.4f}"
        impact_text = (
            f"{arrow} The current value of <b>{full_name}</b> ({feat_display} {unit}) "
            f"is <b style='color:{dir_color};'>{direction}</b> the predicted LogS for "
            f"this molecule. A {'higher' if is_positive else 'lower'} value of this "
            f"descriptor pushes solubility {'upward' if is_positive else 'downward'}."
        )

    return f"""
<div class="dfi-card {card_class}">
  <div class="dfi-rank">#{rank:02d} &nbsp;|&nbsp; TOP SHAP DRIVER</div>
  <div class="dfi-feature-name">{symbol} &nbsp;{feat_name}</div>
  <div class="dfi-full-name">{full_name}</div>
  <div class="dfi-definition">{definition}</div>
  <div class="{impact_class}">{impact_text}</div>
  <div class="dfi-meta">
    <span class="dfi-chip dfi-chip-cat">{category}</span>
    <span class="dfi-chip dfi-chip-val">value: {feat_display}</span>
    <span class="dfi-chip {shap_chip_cls}">SHAP {shap_value:+.4f}</span>
  </div>
</div>
"""


def render_dynamic_feature_insights(
    shap_explanation,
    feature_df: pd.DataFrame,
    top_n: int = 20,
) -> None:
    """
    Render the Dynamic Feature Insight section below the SHAP plot.

    Parameters
    ----------
    shap_explanation : shap.Explanation
        SHAP explanation object returned by the TreeExplainer.
    feature_df : pd.DataFrame
        Single-row feature DataFrame (same input used for prediction).
    top_n : int
        Number of top features to display (default 20).
    """
    shap_vals  = shap_explanation.values[0]          # shape (n_features,)
    feat_names = np.array(shap_explanation.feature_names)

    # Sort by absolute SHAP value descending
    order     = np.argsort(np.abs(shap_vals))[::-1][:top_n]
    top_vals  = shap_vals[order]
    top_names = feat_names[order]

    # Count pos / neg for the summary header
    n_pos = int(np.sum(top_vals > 0))
    n_neg = int(np.sum(top_vals < 0))

    st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
    st.markdown("---")

    st.markdown(f"""
    <div style="font-family:'Orbitron',monospace;font-size:0.88rem;color:#00e5ff;
                letter-spacing:0.06em;margin-bottom:0.4rem;margin-top:0.2rem;">
      🧪 &nbsp; Dynamic Feature Insight &mdash; Top {top_n} SHAP Drivers
    </div>
    <div style="font-size:0.76rem;color:#6b8aad;margin-bottom:1.1rem;
                font-family:'DM Sans',sans-serif;line-height:1.7;">
      The cards below are generated dynamically for <b>this specific molecule</b>
      based on its SHAP decomposition. Each card links a descriptor's scientific
      meaning to its directional impact on the predicted LogS.
      &nbsp;
      <span style="color:#00e5ff;">▲ {n_pos} features increasing solubility</span>
      &nbsp;·&nbsp;
      <span style="color:#a855f7;">▼ {n_neg} features decreasing solubility</span>
    </div>
    """, unsafe_allow_html=True)

    # Split into two equal-width columns for readability
    col_left, col_right = st.columns(2, gap="large")

    for i, (fname, fshap) in enumerate(zip(top_names, top_vals)):
        # Retrieve the actual feature value for this molecule
        fval = float(feature_df[fname].iloc[0]) if fname in feature_df.columns else 0.0

        card_html = _build_insight_html(
            rank       = i + 1,
            feat_name  = fname,
            feat_value = fval,
            shap_value = fshap,
        )

        if i % 2 == 0:
            with col_left:
                st.markdown(card_html, unsafe_allow_html=True)
        else:
            with col_right:
                st.markdown(card_html, unsafe_allow_html=True)

    st.markdown("""
    <div style="font-family:'Space Mono',monospace;font-size:0.6rem;
                color:#1a3a5c;text-align:center;margin-top:0.5rem;">
      Definitions sourced from RDKit documentation · Wildman &amp; Crippen (1999)
      · Ertl (2000) · Labute (2000) · Hall &amp; Kier (1991) · Bertz (1981)
    </div>
    """, unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────────────────────
# DISCLAIMER
# ──────────────────────────────────────────────────────────────────────────────

def render_disclaimer() -> None:
    """
    Render a styled, professional disclaimer box at the bottom of the page.
    """
    st.markdown("""
    <div class="disclaimer-box">
      <div class="disclaimer-title">
        ⚠️ &nbsp; Disclaimer &amp; Limitations
      </div>
      <div class="disclaimer-body">
        This tool is a <b>proof of concept</b> and is still under active development.
        It has <b>not been clinically validated</b> for pharmaceutical or research use.<br><br>
        The model was trained on compounds with solubility data recorded up to
        <b>2019</b>, and was tested on drugs approved after 2019. The model achieved an
        <b>R² greater than 0.80</b>, demonstrating strong predictive performance on
        unseen chemical structures. However, predictions should be interpreted with
        caution and are <b>not a substitute for experimental measurements</b>.<br><br>
        Use for <b>educational and exploratory purposes only</b>. Predictions reflect
        intrinsic aqueous solubility near 25 °C and do not account for formulation
        effects, polymorphism, pH dependence, or biological matrix interactions.
      </div>
    </div>
    """, unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────────────────────
# SHAP
# ──────────────────────────────────────────────────────────────────────────────

def compute_shap(explainer, feature_df):
    return explainer(feature_df)

def plot_shap_waterfall(shap_explanation, max_display=20, mol_smiles=""):
    BG_DEEP  = "#050d1a"; BG_PANEL = "#091527"; BG_GRID = "#0d2340"
    C_BORDER = "#1a3a5c"; C_LABEL  = "#6b8aad"; C_TEXT  = "#e2eaf4"
    C_POS    = "#00e5ff"; C_NEG    = "#a855f7"; C_TITLE = "#00e5ff"

    plt.rcParams.update({
        "figure.facecolor": BG_DEEP,  "axes.facecolor":   BG_PANEL,
        "axes.edgecolor":   C_BORDER, "axes.labelcolor":  C_LABEL,
        "axes.labelsize":   9,        "axes.titlesize":   10,
        "xtick.color":      C_LABEL,  "xtick.labelsize":  8,
        "ytick.color":      C_TEXT,   "ytick.labelsize":  8.5,
        "text.color":       C_TEXT,   "grid.color":       BG_GRID,
        "grid.alpha":       1.0,      "grid.linewidth":   0.6,
        "legend.framealpha":0.15,     "legend.edgecolor": C_BORDER,
        "legend.fontsize":  8,        "font.family":      "monospace",
        "font.size":        9,
    })

    shap_vals  = shap_explanation.values[0]
    feat_names = np.array(shap_explanation.feature_names)
    base_val   = float(shap_explanation.base_values[0])
    pred_val   = base_val + float(np.sum(shap_vals))

    order     = np.argsort(np.abs(shap_vals))[::-1][:max_display]
    top_vals  = shap_vals[order][::-1]
    top_names = feat_names[order][::-1]

    fig, ax = plt.subplots(figsize=(12, max(6, len(top_vals) * 0.38 + 2.2)))
    fig.patch.set_facecolor(BG_DEEP)
    ax.set_facecolor(BG_PANEL)

    colors = [C_POS if v >= 0 else C_NEG for v in top_vals]
    y_pos  = np.arange(len(top_vals))
    bars   = ax.barh(y_pos, top_vals, color=colors, height=0.62,
                     linewidth=0, alpha=0.92, zorder=3)

    x_rng  = np.ptp(top_vals) if np.ptp(top_vals) > 0 else 1.0
    offset = x_rng * 0.018

    for bar, val in zip(bars, top_vals):
        if val >= 0:
            x_txt = bar.get_x() + bar.get_width() + offset
            ha    = "left"
        else:
            x_txt = bar.get_x() - offset
            ha    = "right"

        ax.text(
            x_txt,
            bar.get_y() + bar.get_height() / 2,
            f"{val:+.4f}",
            va="center", ha=ha,
            fontsize=7.5, color=C_TEXT,
            fontfamily="monospace",
            zorder=5,
            clip_on=False,
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(top_names, fontsize=8.5)
    ax.axvline(0, color=C_BORDER, linewidth=1.4, zorder=2)
    ax.xaxis.grid(True, linestyle="--", zorder=0)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(C_BORDER)
    ax.set_xlabel("SHAP Value  -  contribution to predicted LogS",
                  labelpad=10, color=C_LABEL, fontsize=9)

    smiles_lbl = (f"  -  {mol_smiles[:42]}..." if len(mol_smiles) > 42
                  else f"  -  {mol_smiles}" if mol_smiles else "")
    ax.set_title(
        f"SHAP Waterfall  -  Top {max_display} Features{smiles_lbl}\n"
        f"Base value: {base_val:+.4f}   |   "
        f"SHAP sum: {pred_val - base_val:+.4f}   |   "
        f"Predicted LogS: {pred_val:.4f}",
        pad=14, fontsize=9.5, color=C_TITLE,
        fontfamily="monospace", linespacing=1.7, loc="left",
    )
    ax.legend(
        handles=[
            mpatches.Patch(facecolor=C_POS, alpha=0.9,
                           label="Increases LogS  (more soluble)"),
            mpatches.Patch(facecolor=C_NEG, alpha=0.9,
                           label="Decreases LogS  (less soluble)"),
        ],
        loc="lower right", facecolor="#0d1f35", labelcolor=C_TEXT,
    )
    fig.tight_layout(pad=1.8)
    return fig

# ──────────────────────────────────────────────────────────────────────────────
# MOLECULE IMAGE HELPER
# ──────────────────────────────────────────────────────────────────────────────

def mol_to_base64_png(mol, size=(400, 270)) -> str:
    try:
        from rdkit.Chem.Draw import rdMolDraw2D
        drawer = rdMolDraw2D.MolDraw2DCairo(*size)
        drawer.drawOptions().addStereoAnnotation = True
        drawer.DrawMolecule(mol)
        drawer.FinishDrawing()
        bio = io.BytesIO(drawer.GetDrawingText())
    except Exception:
        img = Draw.MolToImage(mol, size=size)
        bio = io.BytesIO()
        img.save(bio, format="PNG")
    return base64.b64encode(bio.getvalue()).decode()

# ──────────────────────────────────────────────────────────────────────────────
# UI COMPONENTS
# ──────────────────────────────────────────────────────────────────────────────

def render_sidebar():
    with st.sidebar:
        st.markdown("""
        <div style="text-align:center;padding:0.5rem 0 1.5rem;">
          <div style="font-family:'Orbitron',monospace;font-size:1.05rem;
                      color:#00e5ff;text-shadow:0 0 12px rgba(0,229,255,0.5);
                      letter-spacing:0.05em;line-height:1.4;">
            &#11041; SolubilityXP
          </div>
          <div style="font-family:'Space Mono',monospace;font-size:0.6rem;
                      color:#6b8aad;letter-spacing:0.2em;margin-top:0.4rem;">
            CHEMINFORMATICS PLATFORM
          </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<div class="section-title">About</div>',
                    unsafe_allow_html=True)
        st.markdown("""
        <div class="pharm-card" style="font-size:0.8rem;color:#a0b8d0;line-height:1.7;">
          Predict aqueous solubility (<b>LogS</b>) of drug-like compounds from
          their SMILES notation using an XGBoost regression model trained on
          curated pharmaceutical data. Predictions are translated into
          <b>pre-formulation friendly solubility bands</b> (mg/mL, ~25&nbsp;&deg;C)
          to support <b>Intelligent Drug Delivery</b> decisions such as when
          to consider solid dispersions, lipid systems, or other enabling
          technologies.
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<div class="section-title">ML Architecture</div>',
                    unsafe_allow_html=True)
        st.markdown("""
        <div class="pharm-card" style="font-size:0.78rem;line-height:1.9;color:#a0b8d0;">
          <span class="pharm-badge">XGBoost</span>
          <span class="pharm-badge pharm-badge-green">2500 Trees</span>
          <span class="pharm-badge pharm-badge-purple">LR 0.01</span><br><br>
          <b>Features:</b><br>
          &nbsp;&#183; Morgan FP (r=2, 2048-bit)<br>
          &nbsp;&#183; RDKit Descriptors (200+)<br><br>
          <b>Standardization:</b><br>
          &nbsp;&#183; Largest Fragment (desalt)<br>
          &nbsp;&#183; Normalization<br>
          &nbsp;&#183; Tautomer Canonicalization
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<div class="section-title">Interpretability</div>',
                    unsafe_allow_html=True)
        st.markdown("""
        <div class="pharm-card" style="font-size:0.78rem;color:#a0b8d0;line-height:1.7;">
          SHAP <b>TreeExplainer</b> decomposes each prediction into individual
          feature contributions, showing how lipophilicity (MolLogP),
          molecular size, charge and surface descriptors increase or decrease
          the predicted LogS. This turns the XGBoost model into a
          <b>hybrid black/white-box tool</b> that formulation scientists can
          interrogate rather than treat as a pure black box.
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<div class="section-title">Solubility Classes</div>',
                    unsafe_allow_html=True)
        st.markdown("""
        <div class="pharm-card" style="font-size:0.75rem;color:#8aa2c0;line-height:1.8;">
          Classes such as <i>Highly Soluble</i> or <i>Poorly Soluble</i> are
          mapped to approximate aqueous concentrations (mg/mL) inspired by
          USP/EP relative solubility ranges. They are intended for
          pre-formulation decision support rather than exact biowaiver
          assessments.
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<div class="section-title">Model Scope & Limitations</div>',
                    unsafe_allow_html=True)
        st.markdown("""
        <div class="pharm-card" style="font-size:0.75rem;color:#8aa2c0;line-height:1.9;">
          This model is trained on drug-like <b>small molecules</b> and predicts
          intrinsic aqueous solubility (LogS) near 25&nbsp;&deg;C in water.
          Predictions are intended as <b>pre-formulation decision support</b>
          and should complement, not replace, experimental solubility studies.
          The model is not suitable for peptides, biologics, or chemotypes far
          outside the training chemical space.
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<div class="section-title">References</div>',
                    unsafe_allow_html=True)
        st.markdown("""
        <div style="font-size:0.72rem;color:#4a6a8a;line-height:1.8;padding:0 0.2rem;">
          &#183; Delaney, J.S. (2004) <i>J. Chem. Inf. Comput. Sci.</i><br>
          &#183; Chen &amp; Guestrin (2016) XGBoost, KDD<br>
          &#183; Lundberg &amp; Lee (2017) SHAP, NeurIPS<br>
          &#183; RDKit: Open-Source Cheminformatics<br>
          &#183; USP/EP solubility terminology (relative solubility tables)
        </div>
        """, unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("""
        <div style="font-family:'Space Mono',monospace;font-size:0.6rem;
                    color:#2a4a6a;text-align:center;padding-top:0.2rem;">
          &copy; 2026 SolubilityXP<br>
          Built with Streamlit &middot; RDKit &middot; XGBoost &middot; SHAP
        </div>
        """, unsafe_allow_html=True)


def render_header():
    st.markdown("""
    <div style="display:flex;align-items:center;gap:1.5rem;
                border-bottom:1px solid rgba(0,229,255,0.15);
                padding-bottom:1.25rem;margin-bottom:1.75rem;">
      <div style="font-size:2.8rem;line-height:1;">&#11041;</div>
      <div>
        <div style="font-family:'Orbitron',monospace;font-size:1.6rem;font-weight:900;
                    color:#00e5ff;text-shadow:0 0 22px rgba(0,229,255,0.45);
                    letter-spacing:0.04em;line-height:1.15;">
          SolubilityXP
        </div>
        <div style="font-family:'Space Mono',monospace;font-size:0.7rem;
                    color:#6b8aad;letter-spacing:0.18em;margin-top:0.3rem;">
          AQUEOUS SOLUBILITY PREDICTION &nbsp;&middot;&nbsp; XGBOOST + SHAP
          &nbsp;&middot;&nbsp; RDKIT PIPELINE
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)


def render_structure_card(mol, canonical_smiles: str):
    st.markdown('<div class="section-title">Standardized Structure</div>',
                unsafe_allow_html=True)
    img_b64 = mol_to_base64_png(mol, size=(400, 270))
    st.markdown(f"""
    <div class="pharm-card" style="text-align:center;padding:1rem;">
      <img src="data:image/png;base64,{img_b64}"
           style="max-width:100%;border-radius:8px;
                  background:#ffffff;padding:6px;" />
      <div style="font-family:'Space Mono',monospace;font-size:0.56rem;
                  color:#2a4a6a;margin-top:0.7rem;
                  word-break:break-all;line-height:1.6;">
        {canonical_smiles}
      </div>
    </div>
    """, unsafe_allow_html=True)


def render_prediction_card(logs_pred: float, mw: float, sol_c: float,
                           cat_label: str, cat_color: str):
    st.markdown('<div class="section-title">Prediction Results</div>',
                unsafe_allow_html=True)

    logs_color = (
        "#00ff9d" if logs_pred >= -2 else
        "#00e5ff" if logs_pred >= -4 else
        "#f59e0b" if logs_pred >= -6 else
        "#ef4444"
    )
    r = int(cat_color[1:3], 16)
    g = int(cat_color[3:5], 16)
    b = int(cat_color[5:7], 16)
    badge_bg     = f"rgba({r},{g},{b},0.13)"
    badge_border = f"rgba({r},{g},{b},0.40)"

    preform_note = PRE_FORMULATION_NOTES.get(cat_label, "")

    st.markdown(f"""
    <div class="pharm-card" style="padding:1.25rem 1.5rem;">

      <div style="font-family:'Space Mono',monospace;font-size:0.58rem;
                  letter-spacing:0.14em;color:#6b8aad;text-transform:uppercase;
                  margin-bottom:0.4rem;">
        Solubility Class (Aqueous, ~25 °C)
      </div>
      <div style="display:inline-block;
                  background:{badge_bg};
                  border:1.5px solid {badge_border};
                  border-radius:8px;
                  padding:0.3rem 0.85rem;
                  font-family:'Orbitron',monospace;
                  font-size:0.85rem;
                  font-weight:700;
                  color:{cat_color};
                  text-shadow:0 0 12px {cat_color}55;
                  margin-bottom:0.7rem;
                  letter-spacing:0.04em;">
        {cat_label}
      </div>

      <div style="font-size:0.72rem;color:#8aa2c0;line-height:1.7;
                  margin-bottom:1.0rem;">
        {preform_note}
      </div>

      <div style="border-top:1px solid rgba(0,229,255,0.1);
                  margin-bottom:0.9rem;"></div>

      <div style="font-family:'Space Mono',monospace;font-size:0.58rem;
                  letter-spacing:0.14em;color:#6b8aad;text-transform:uppercase;
                  margin-bottom:0.3rem;">
        Predicted LogS (mol/L)
      </div>
      <div style="font-family:'Orbitron',monospace;font-size:2rem;font-weight:900;
                  color:{logs_color};text-shadow:0 0 18px {logs_color}66;
                  line-height:1.1;margin-bottom:0.4rem;">
        {logs_pred:.4f}
      </div>
      <div style="font-family:'Space Mono',monospace;font-size:0.6rem;
                  color:#2a4a6a;margin-bottom:1.1rem;">
        LogS model was trained on experimental aqueous solubility data.
      </div>

      <div style="border-top:1px solid rgba(0,229,255,0.1);
                  margin-bottom:0.9rem;"></div>

    </div>
    """, unsafe_allow_html=True)

    st.markdown(f"""
    <div class="pharm-card" style="padding:1rem 1.5rem;margin-top:-0.6rem;">
      <table style="width:100%;border-collapse:collapse;">
        <tr>
          <td style="width:50%;vertical-align:top;padding-right:0.5rem;">
            <div style="font-family:'Space Mono',monospace;font-size:0.58rem;
                        color:#6b8aad;letter-spacing:0.12em;text-transform:uppercase;
                        margin-bottom:0.2rem;">
              Est. Concentration
            </div>
            <div style="font-size:1.05rem;font-weight:600;color:#f59e0b;
                        font-family:'DM Sans',sans-serif;">
              {sol_c:.4f}
              <span style="font-size:0.7rem;color:#6b8aad;font-weight:400;">mg/mL</span>
            </div>
          </td>
          <td style="width:50%;vertical-align:top;text-align:right;">
            <div style="font-family:'Space Mono',monospace;font-size:0.58rem;
                        color:#6b8aad;letter-spacing:0.12em;text-transform:uppercase;
                        margin-bottom:0.2rem;">
              Molecular Weight
            </div>
            <div style="font-size:1.05rem;font-weight:600;color:#e2eaf4;
                        font-family:'DM Sans',sans-serif;">
              {mw:.2f}
              <span style="font-size:0.7rem;color:#6b8aad;font-weight:400;">g/mol</span>
            </div>
          </td>
        </tr>
      </table>
      <div style="font-family:'Space Mono',monospace;font-size:0.58rem;
                  color:#2a4a6a;margin-top:0.7rem;text-align:center;">
        [Conc] = 10^LogS × MW   (approximate intrinsic solubility)
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(f"""
    <div class="pharm-card" style="padding:0.9rem 1.1rem;margin-top:0.8rem;">
      <div style="font-family:'Space Mono',monospace;font-size:0.58rem;
                  color:#6b8aad;letter-spacing:0.12em;text-transform:uppercase;
                  margin-bottom:0.4rem;">
        Formulation Insight
      </div>
      <div style="font-size:0.76rem;color:#a0b8d0;line-height:1.8;">
        For <b>{cat_label}</b> compounds, aqueous solubility can influence
        dosage-form selection. At this level of intrinsic solubility,
        formulation scientists may consider
        <span style="color:#00e5ff;">
        { 'conventional IR tablets/capsules' if cat_label in ['Highly Soluble','Freely Soluble']
          else 'enabling technologies (e.g., solid dispersions, particle-size reduction, lipid-based systems, nano-carriers or prodrugs)' }
        </span>
        depending on dose strength and overall biopharmaceutical risk.
      </div>
    </div>
    """, unsafe_allow_html=True)


def render_shap_section(explainer, feature_df, canonical_smiles: str):
    st.markdown("<div style='height:0.4rem;'></div>", unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("""
    <div style="font-family:'Orbitron',monospace;font-size:0.88rem;color:#00e5ff;
                letter-spacing:0.06em;margin-bottom:1rem;margin-top:0.2rem;">
      &#11041; &nbsp; SHAP Interpretability &mdash; Feature Impact Analysis
    </div>
    """, unsafe_allow_html=True)

    shap_col, shap_note = st.columns([3, 1], gap="large")

    with shap_col:
        with st.spinner("Computing SHAP values ..."):
            shap_expl = compute_shap(explainer, feature_df)
        shap_fig = plot_shap_waterfall(
            shap_expl, max_display=20, mol_smiles=canonical_smiles
        )
        st.pyplot(shap_fig, use_container_width=True)
        plt.close(shap_fig)

    with shap_note:
        base_val    = float(shap_expl.base_values[0])
        total_shap  = float(np.sum(shap_expl.values[0]))
        final_val   = base_val + total_shap
        delta_color = "#00ff9d" if total_shap >= 0 else "#a855f7"

        st.markdown(f"""
        <div class="pharm-card" style="padding:1.1rem 1.2rem;margin-top:0.4rem;">
          <div style="font-family:'Space Mono',monospace;font-size:0.58rem;
                      color:#6b8aad;letter-spacing:0.12em;text-transform:uppercase;
                      margin-bottom:0.25rem;">Base Value</div>
          <div style="font-size:1.05rem;color:#e2eaf4;font-weight:500;
                      margin-bottom:0.8rem;font-family:'DM Sans',sans-serif;">
            {base_val:.4f}
          </div>
          <div style="font-family:'Space Mono',monospace;font-size:0.58rem;
                      color:#6b8aad;letter-spacing:0.12em;text-transform:uppercase;
                      margin-bottom:0.25rem;">Total SHAP &Delta;</div>
          <div style="font-size:1.05rem;color:{delta_color};font-weight:600;
                      margin-bottom:0.8rem;font-family:'DM Sans',sans-serif;">
            {total_shap:+.4f}
          </div>
          <div style="border-top:1px solid rgba(0,229,255,0.1);
                      margin-bottom:0.8rem;"></div>
          <div style="font-family:'Space Mono',monospace;font-size:0.58rem;
                      color:#6b8aad;letter-spacing:0.12em;text-transform:uppercase;
                      margin-bottom:0.25rem;">Final Output</div>
          <div style="font-family:'Orbitron',monospace;font-size:1.3rem;
                      font-weight:900;color:#00e5ff;
                      text-shadow:0 0 12px rgba(0,229,255,0.45);">
            {final_val:.4f}
          </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="pharm-card" style="padding:1rem 1.1rem;margin-top:0;">
          <div style="font-family:'Space Mono',monospace;font-size:0.58rem;
                      color:#6b8aad;letter-spacing:0.12em;text-transform:uppercase;
                      margin-bottom:0.6rem;">Legend</div>
          <div style="font-size:0.76rem;color:#a0b8d0;line-height:2.0;">
            <span style="color:#00e5ff;font-size:0.9rem;">&#9632;</span>
            &nbsp;Positive &rarr; more soluble<br>
            <span style="color:#a855f7;font-size:0.9rem;">&#9632;</span>
            &nbsp;Negative &rarr; less soluble
          </div>
          <div style="font-size:0.68rem;color:#2a4a6a;margin-top:0.5rem;
                      font-family:'Space Mono',monospace;line-height:1.7;">
            Bar length = magnitude of<br>
            feature contribution for<br>
            this specific molecule.
          </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="pharm-card" style="padding:0.9rem 1.0rem;margin-top:0.8rem;">
          <div style="font-family:'Space Mono',monospace;font-size:0.58rem;
                      color:#6b8aad;letter-spacing:0.12em;text-transform:uppercase;
                      margin-bottom:0.5rem;">Formulation-Focused Note</div>
          <div style="font-size:0.74rem;color:#a0b8d0;line-height:1.8;">
            SHAP bars indicate which descriptors (e.g., lipophilicity, molecular
            size, polar surface, charge) are driving this molecule towards
            higher or lower solubility. This helps identify whether formulation
            should primarily target <i>lipophilicity reduction</i>,
            <i>ionization modulation</i> or <i>particle engineering</i>.
          </div>
        </div>
        """, unsafe_allow_html=True)

    return shap_expl


# ──────────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────────

def main():
    render_sidebar()
    render_header()

    model, config = load_assets()
    explainer     = build_explainer(model)

    for key, default in [("_smiles_pending", ""), ("_smiles_value", "")]:
        if key not in st.session_state:
            st.session_state[key] = default

    if st.session_state["_smiles_pending"]:
        st.session_state["_smiles_value"] = st.session_state["_smiles_pending"]
        st.session_state["_smiles_pending"] = ""

    col_input, col_info = st.columns([3, 2], gap="large")

    with col_input:
        st.markdown('<div class="section-title">Molecular Input</div>',
                    unsafe_allow_html=True)

        smiles_input = st.text_input(
            label            = "Enter SMILES",
            value            = st.session_state["_smiles_value"],
            placeholder      = "e.g.  CC(=O)Oc1ccccc1C(=O)O  (Aspirin)",
            label_visibility = "collapsed",
        )
        st.session_state["_smiles_value"] = smiles_input

        st.markdown("""
        <div style="font-family:'Space Mono',monospace;font-size:0.62rem;
                    color:#4a6a8a;margin:0.4rem 0 0.8rem;letter-spacing:0.05em;">
          EXAMPLES &rarr;
        </div>
        """, unsafe_allow_html=True)

        examples = {
            "Aspirin":     "CC(=O)Oc1ccccc1C(=O)O",
            "Ibuprofen":   "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
            "Caffeine":    "Cn1cnc2c1c(=O)n(c(=O)n2C)C",
            "Paracetamol": "CC(=O)Nc1ccc(O)cc1",
        }
        ecols = st.columns(4)
        for i, (name, smi) in enumerate(examples.items()):
            if ecols[i].button(name, key=f"ex_{name}"):
                st.session_state["_smiles_pending"] = smi
                st.rerun()

        predict_btn = st.button("&#11041;  RUN PREDICTION", use_container_width=True)

    with col_info:
        st.markdown('<div class="section-title">Model Info</div>',
                    unsafe_allow_html=True)
        n_features = len(config.get("features", []))
        st.markdown(f"""
        <div class="pharm-card" style="font-size:0.8rem;color:#a0b8d0;line-height:2.1;">
          <span style="color:#6b8aad;font-family:'Space Mono',monospace;
                       font-size:0.65rem;">ESTIMATORS</span><br>
          <span style="color:#00e5ff;">2 500 trees &nbsp;&middot;&nbsp; depth 7</span><br>
          <span style="color:#6b8aad;font-family:'Space Mono',monospace;
                       font-size:0.65rem;">FEATURE SPACE</span><br>
          <span style="color:#00ff9d;">{n_features:,} dimensions</span><br>
          <span style="color:#6b8aad;font-family:'Space Mono',monospace;
                       font-size:0.65rem;">FINGERPRINT</span><br>
          <span style="color:#a855f7;">Morgan r=2 &nbsp;&middot;&nbsp; 2048-bit</span><br>
          <span style="color:#6b8aad;font-family:'Space Mono',monospace;
                       font-size:0.65rem;">REGULARIZATION</span><br>
          <span style="color:#f59e0b;">&lambda;=5 &nbsp;&middot;&nbsp; &alpha;=2
                       &nbsp;&middot;&nbsp; &gamma;=0.1</span>
        </div>
        """, unsafe_allow_html=True)

    if predict_btn:
        if not smiles_input.strip():
            st.warning("Please enter a SMILES string before running prediction.")
            return

        with st.spinner("Standardizing molecule ..."):
            mol, result = standardize_smiles(smiles_input)

        if mol is None:
            st.error(f"**Standardization failed:** {result}")
            return

        canonical_smiles = result

        with st.spinner("Extracting features ..."):
            feature_df = extract_features(mol, config)

        with st.spinner("Running model ..."):
            logs_pred = predict_logs(model, feature_df)

        mw        = Descriptors.MolWt(mol)
        sol_c     = (10 ** logs_pred) * mw
        cat_label, cat_color = solubility_category_from_mgml(sol_c)

        st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)

        col_struct, col_pred = st.columns([1, 1], gap="large")

        with col_struct:
            render_structure_card(mol, canonical_smiles)

        with col_pred:
            render_prediction_card(logs_pred, mw, sol_c, cat_label, cat_color)

        # ── SHAP plot ─────────────────────────────────────────────────────────
        shap_expl = render_shap_section(explainer, feature_df, canonical_smiles)

        # ── DYNAMIC FEATURE INSIGHTS (synced to SHAP) ────────────────────────
        with st.expander(
            "🧪  Dynamic Feature Insight — Top 20 SHAP Drivers Explained",
            expanded=True,
        ):
            render_dynamic_feature_insights(shap_expl, feature_df, top_n=20)

        # ── Raw feature vector ────────────────────────────────────────────────
        with st.expander("🔬  View Raw Feature Vector (first 50 features)"):
            display_df         = feature_df.T.reset_index()
            display_df.columns = ["Feature", "Value"]
            display_df         = display_df.head(50)
            st.dataframe(
                display_df.style
                    .format({"Value": "{:.6f}"})
                    .background_gradient(cmap="Blues", subset=["Value"]),
                use_container_width=True,
                height=350,
            )

        # ── DISCLAIMER (appears after every prediction) ───────────────────────
        render_disclaimer()

    else:
        st.markdown("""
        <div style="text-align:center;padding:4rem 2rem;
                    border:1px dashed rgba(0,229,255,0.12);
                    border-radius:12px;margin-top:1rem;">
          <div style="font-size:3rem;margin-bottom:1rem;opacity:0.3;">&#11041;</div>
          <div style="font-family:'Space Mono',monospace;font-size:0.8rem;
                      color:#2a4a6a;letter-spacing:0.1em;line-height:2;">
            ENTER A SMILES STRING ABOVE AND CLICK<br>
            <span style="color:#1a6a8a;">&#11041; RUN PREDICTION</span><br>
            TO START THE ANALYSIS PIPELINE
          </div>
        </div>
        """, unsafe_allow_html=True)

        # ── Disclaimer always visible on the empty state too ──────────────────
        render_disclaimer()


if __name__ == "__main__":
    main()
