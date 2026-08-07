import streamlit as st
import tensorflow as tf
import numpy as np

from PIL import Image
from tensorflow.keras.applications.mobilenet_v3 import preprocess_input

# =====================================
# Page Configuration
# =====================================

st.set_page_config(
    page_title="MangoVision AI",
    page_icon="🥭",
    layout="centered"
)

# =====================================
# Title
# =====================================

st.title("🥭 MangoVision AI")

st.markdown("""
### AI Powered Mango Leaf Analysis

This system can:

✅ Detect Mango Leaf Diseases

✅ Identify Mango Variety (if healthy)

""")

# =====================================
# Load Models
# =====================================

@st.cache_resource
def load_models():

    disease_model = tf.keras.models.load_model(
        "models/mango_disease_detection_mobilenetv3.keras"
    )

    variety_model = tf.keras.models.load_model(
        "models/mango_classification_mobilenetv3_model.keras"
    )

    return disease_model, variety_model


disease_model, variety_model = load_models()

# =====================================
# Image Preprocessing
# =====================================

IMG_SIZE = (224, 224)

DISEASE_CLASSES = [
    "Anthracnose",
    "Bacterial Canker",
    "Cutting Weevil",
    "Die Back",
    "Gall Midge",
    "Healthy",
    "Powdery Mildew",
    "Sooty Mould"
]

VARIETY_CLASSES = [
    "Amrapali",
    "Baiganpalli",
    "Dasheri",
    "Hapus",
    "Kalmi",
    "Kesar",
    "Neelam",
    "Ranwal"
]

def preprocess_image(img):

    img = img.resize(IMG_SIZE)

    img = np.array(img)

    img = preprocess_input(img)

    img = np.expand_dims(img, axis=0)

    return img

# =====================================
# Upload Image
# =====================================

uploaded_file = st.file_uploader(
    "📤 Upload a Mango Leaf Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Leaf Image",
        use_container_width=True
    )
    

if st.button("🔍 Analyze Leaf"):

    input_image = preprocess_image(image)

    # Disease Prediction
    disease_prediction = disease_model.predict(input_image, verbose=0)

    disease_index = np.argmax(disease_prediction)

    disease_confidence = float(np.max(disease_prediction) * 100)

    predicted_disease = DISEASE_CLASSES[disease_index]

    # -------------------------------
    # Healthy Leaf
    # -------------------------------

    if predicted_disease == "Healthy":

        variety_prediction = variety_model.predict(input_image, verbose=0)

        variety_index = np.argmax(variety_prediction)

        variety_confidence = float(np.max(variety_prediction) * 100)

        predicted_variety = VARIETY_CLASSES[variety_index]

        st.success("🌿 Leaf Status : Healthy")

        st.subheader("🥭 Mango Variety")

        st.write(f"**{predicted_variety}**")

        st.write(f"**Confidence : {variety_confidence:.2f}%**")

    # -------------------------------
    # Diseased Leaf
    # -------------------------------

    else:

        st.success("🍂 Leaf Status : Diseased")

        st.subheader("🦠 Disease Detected")

        st.write(f"**{predicted_disease}**")

        st.write(f"**Confidence : {disease_confidence:.2f}%**")