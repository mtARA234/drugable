
import streamlit as st
import numpy as np
import os
import joblib
from rdkit import Chem
from rdkit.Chem import AllChem, DataStructs

# ===============================
# CONFIG
# ===============================
st.set_page_config(page_title="AI Drug Discovery", layout="wide")
st.title("🧪 AI Drug Discovery Platform for antidepressants")

# ===============================
# TARGETS (MUST MATCH TRAINING)
# ===============================
TARGETS = ["SERT", "DAT", "D2", "D3", "D4", "5HT1A", "5HT6", "5HT7"]

# ===============================
# FEATURE GENERATOR (MUST MATCH TRAINING)
# ===============================
FP_SIZE = 2048

def smiles_to_features(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=FP_SIZE)
    arr = np.zeros((FP_SIZE,), dtype=int)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr

# ===============================
# LOAD MODELS SAFELY
# ===============================
@st.cache_resource
def load_models():
    ic50_models = {}

    for t in TARGETS:
        path = f"{t}_IC50_model.pkl"
        if os.path.exists(path):
            ic50_models[t] = joblib.load(path)

    tox_model = joblib.load("tox_model.pkl") if os.path.exists("tox_model.pkl") else None
    compat_model = joblib.load("compatibility_xgb.pkl") if os.path.exists("compatibility_xgb.pkl") else None

    return ic50_models, tox_model, compat_model

ic50_models, tox_model, compat_model = load_models()

# ===============================
# EXCIPIENTS (EXPANDED)
# ===============================
excipients = {
    "Lactose": "C(C1C(C(C(C(O1)O)O)O)O)O",
    "Ethanol": "CCO",
    "Sodium Benzoate": "C1=CC=C(C=C1)C(=O)[O-].[Na+]",
    "Sucrose": "C(C1C(C(C(C(O1)O)O)O)O)O",
    "Glycerol": "C(C(CO)O)O",
    "Propylene Glycol": "CC(O)CO",
    "Mannitol": "C(C(C(C(C(CO)O)O)O)O)O",
    "Starch": "C6H10O5",
    "Citric Acid": "C(C(=O)O)C(CC(=O)O)(C(=O)O)O",
    "Polysorbate": "CC(C)CCCC(C)CCCC(C)C"
}

# ===============================
# PREDICTION FUNCTIONS
# ===============================
def predict_ic50(smiles, selected_targets):
    features = smiles_to_features(smiles)
    if features is None:
        return None

    results = {}

    for t in selected_targets:
        if t not in ic50_models:
            results[t] = "Model not available"
            continue

        model = ic50_models[t]

        try:
            pIC50 = model.predict(features.reshape(1, -1))[0]

            # 🔥 CRITICAL FIX: clip to realistic biochemical range
            pIC50 = np.clip(pIC50, 3, 10)

            IC50_nM = 10 ** (9 - pIC50)

            results[t] = {
                "pIC50": round(float(pIC50), 2),
                "IC50": round(float(IC50_nM), 2)
            }

        except Exception as e:
            results[t] = f"Error: {str(e)}"

    return results


def predict_toxicity(smiles):
    if tox_model is None:
        return "Model not available"

    features = smiles_to_features(smiles)
    if features is None:
        return "Invalid SMILES"

    try:
        pred = tox_model.predict(features.reshape(1, -1))[0]
        return "Toxic" if pred == 1 else "Non-toxic"
    except:
        return "Prediction error"


def predict_compatibility(drug, excipient):
    if compat_model is None:
        return "Model not available", 0

    fp1 = smiles_to_features(drug)
    fp2 = smiles_to_features(excipient)

    if fp1 is None or fp2 is None:
        return "Invalid", 0

    features = np.concatenate([fp1, fp2])

    try:
        prob = compat_model.predict_proba(features.reshape(1, -1))[0][1]
        label = "Compatible" if prob > 0.5 else "Incompatible"
        return label, round(float(prob), 2)
    except:
        return "Prediction error", 0


# ===============================
# UI INPUT
# ===============================
smiles = st.text_input("Enter Drug SMILES")

selected_targets = st.multiselect(
    "Select Targets for IC50 Prediction",
    TARGETS
)

predict_tox = st.checkbox("Predict Toxicity")
predict_comp = st.checkbox("Predict Compatibility")

excipient_choice = st.selectbox(
    "Select Excipient",
    list(excipients.keys())
)

# ===============================
# RUN BUTTON
# ===============================
if st.button("Run Prediction"):

    if not smiles:
        st.warning("Please enter SMILES")
    else:
        st.subheader("📊 Results")

        # ===============================
        # IC50
        # ===============================
        st.write("### IC50 Predictions")

        ic50_results = predict_ic50(smiles, selected_targets)

        if ic50_results:
            for t, res in ic50_results.items():
                if isinstance(res, dict):
                    st.write(
                        f"**{t}** → pIC50: {res['pIC50']} | IC50: {res['IC50']} nM"
                    )
                else:
                    st.warning(f"{t}: {res}")

        # ===============================
        # TOXICITY
        # ===============================
        if predict_tox:
            st.write("### Toxicity")
            st.success(predict_toxicity(smiles))

        # ===============================
        # COMPATIBILITY
        # ===============================
        if predict_comp:
            st.write("### Compatibility")
            label, prob = predict_compatibility(smiles, excipients[excipient_choice])
            st.write(f"{label} (Confidence: {prob})")
     