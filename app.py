import os
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
import tensorflow as tf

st.set_page_config(
    page_title="Concrete Structural Defect Classifier",
    page_icon="🏗️",
    layout="wide",
)

MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "best_model.keras")
CLASSES_PATH = os.path.join(MODEL_DIR, "class_names.txt")
IMG_SIZE = (224, 224)

ACTION_MAP = {
    "Major Crack": ("High Priority", "Stop load/monitor closely; schedule structural engineer inspection & crack injection/repair."),
    "Spalling": ("High Priority", "Inspect exposed reinforcement/corrosion risk; perform concrete patching and protective coating."),
    "Peeling": ("Medium Priority", "Check moisture ingress and surface delamination; clean, prime, and recoat."),
    "Minor Crack": ("Medium Priority", "Log crack width/length, re-inspect on next cycle, and seal if water ingress occurs."),
    "Algae": ("Low–Medium Priority", "Wash biological growth, check drainage/seepage, and apply anti-fungal treatment."),
    "Stain": ("Low Priority", "Identify source (runoff/rust/oil), clean surface, and verify no active leakage."),
    "Normal": ("No Action", "Surface appears intact; continue routine preventive inspection."),
    "Wall": ("Reference / Unclassified Defect", "General wall surface image; verify framing or crop closer to suspected defect."),
}

def ensure_model_file():
    if os.path.exists(MODEL_PATH):
        return True
    drive_file_id = st.secrets.get("MODEL_GDRIVE_ID", "") if hasattr(st, "secrets") else ""
    if not drive_file_id:
        return False
    os.makedirs(MODEL_DIR, exist_ok=True)
    try:
        import gdown
        url = f"https://drive.google.com/uc?id={drive_file_id}"
        gdown.download(url, MODEL_PATH, quiet=False)
        return os.path.exists(MODEL_PATH)
    except Exception as exc:
        st.error(f"Failed to download model from Google Drive: {exc}")
        return False

@st.cache_resource
def load_artifacts():
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    if os.path.exists(CLASSES_PATH):
        with open(CLASSES_PATH, "r", encoding="utf-8") as f:
            classes = [line.strip() for line in f if line.strip()]
    else:
        classes = [f"Class_{i}" for i in range(model.output_shape[-1])]
    return model, classes

st.title("Concrete Structural Defect Classification Dashboard")
st.caption("Powered by fine-tuned ResNet50 (selected over EfficientNetB0 and MobileNetV2 on Macro F1)")

if not ensure_model_file():
    st.error(
        "Model file not found at `models/best_model.keras`. "
        "Add the file locally or set `MODEL_GDRIVE_ID` in Streamlit Secrets."
    )
    st.stop()

model, class_names = load_artifacts()

with st.sidebar:
    st.header("Model Summary (Test Set)")
    st.dataframe(
        pd.DataFrame({
            "Model": ["ResNet50", "EfficientNetB0", "MobileNetV2"],
            "Macro F1": [0.7657, 0.7110, 0.7054],
            "Acc": [0.7443, 0.7354, 0.6966],
            "Size (MB)": [201.1, 16.4, 9.3],
        }),
        hide_index=True,
        use_container_width=True,
    )
    st.info("Screening aid only—final structural safety decisions require a qualified engineer.")

uploaded = st.file_uploader("Upload a concrete surface image", type=["jpg", "jpeg", "png", "webp"])

if uploaded is not None:
    image = Image.open(uploaded).convert("RGB")
    resized = image.resize(IMG_SIZE)
    arr = np.expand_dims(np.asarray(resized, dtype=np.float32), axis=0)

    probs = model.predict(arr, verbose=0)[0]
    top_idx = int(np.argmax(probs))
    pred_class = class_names[top_idx] if top_idx < len(class_names) else f"Class_{top_idx}"
    confidence = float(probs[top_idx])

    col1, col2 = st.columns([1, 1.2])
    with col1:
        st.image(image, caption="Uploaded Image", use_container_width=True)

    with col2:
        st.metric("Predicted Class", pred_class, f"{confidence * 100:.2f}% confidence")
        severity, advice = ACTION_MAP.get(pred_class, ("Review", "Inspect manually and log findings."))
        st.write(f"**Triage Level:** {severity}")
        st.write(f"**Recommended Action:** {advice}")

        prob_df = pd.DataFrame({
            "Class": class_names[:len(probs)],
            "Probability": probs,
        }).sort_values("Probability", ascending=False)
        st.bar_chart(prob_df.set_index("Class"))
        st.dataframe(prob_df.assign(Probability=lambda d: (d["Probability"] * 100).round(2)), hide_index=True)
