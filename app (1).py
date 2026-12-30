
import streamlit as st
import tensorflow as tf
import numpy as np
import json
from PIL import Image

# Page configuration
st.set_page_config(
    page_title="Plant Disease Detection",
    page_icon="🌱",
    layout="centered"
)

# Load trained model and class names
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model(
        "plant_disease_efficientnet_finetuned.keras"
    )

    with open("class_names.json", "r") as f:
        class_names = json.load(f)

    return model, class_names

model, class_names = load_model()

# Application title
st.title("🌱 Plant Disease Detection")
st.write("Upload a plant leaf image to identify its disease.")

# Upload image
uploaded_file = st.file_uploader(
    "Choose a leaf image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded Leaf Image")

    if st.button("Detect Disease"):

        resized_image = image.resize((224, 224))

        image_array = np.array(resized_image, dtype=np.float32)
        image_batch = np.expand_dims(image_array, axis=0)

        predictions = model.predict(image_batch, verbose=0)

        predicted_index = np.argmax(predictions[0])
        confidence = float(predictions[0][predicted_index]) * 100

        st.subheader("Prediction Result")

        st.success(
            f"Detected: {class_names[predicted_index]}"
        )

        st.metric("Confidence", f"{confidence:.2f}%")

        st.info(
            "Please verify the result with an agricultural expert "
            "before taking treatment decisions."
        )
