
import streamlit as st
import tensorflow as tf
import numpy as np
import json
import matplotlib.pyplot as plt
from PIL import Image

st.set_page_config(
    page_title="Plant Disease Detection",
    page_icon="🌱",
    layout="centered"
)

@st.cache_resource
def load_model():
    model = tf.keras.models.load_model(
        "plant_disease_efficientnet_finetuned.keras"
    )

    with open("class_names.json", "r") as f:
        class_names = json.load(f)

    base = model.get_layer("efficientnetb0")

    grad_model = tf.keras.Model(
        inputs=base.input,
        outputs=[
            base.get_layer("top_conv").output,
            base.output
        ]
    )

    return model, class_names, grad_model


model, class_names, grad_model = load_model()


def make_gradcam(image_array, class_index):

    image_batch = tf.convert_to_tensor(
        image_array[np.newaxis, ...],
        dtype=tf.float32
    )

    augmentation = model.get_layer("sequential")
    processed_image = augmentation(
        image_batch, training=False
    )

    with tf.GradientTape() as tape:

        conv_outputs, base_outputs = grad_model(
            processed_image, training=False
        )

        x = model.get_layer(
            "global_average_pooling2d_3"
        )(base_outputs)

        x = model.get_layer("dropout_4")(
            x, training=False
        )

        predictions = model.get_layer("dense_5")(x)

        loss = predictions[:, class_index]

    grads = tape.gradient(loss, conv_outputs)

    weights = tf.reduce_mean(grads, axis=(0, 1, 2))

    heatmap = tf.reduce_sum(
        conv_outputs[0] * weights,
        axis=-1
    )

    heatmap = tf.maximum(heatmap, 0)
    heatmap /= tf.reduce_max(heatmap) + 1e-10

    return heatmap.numpy()


st.title("🌱 Plant Disease Detection")
st.write(
    "Upload a plant leaf image to identify its disease "
    "using deep learning."
)

uploaded_file = st.file_uploader(
    "Upload a leaf image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded Leaf Image")

    if st.button("Detect Disease"):

        resized_image = image.resize((224, 224))

        image_array = np.array(
            resized_image, dtype=np.float32
        )

        image_batch = np.expand_dims(
            image_array, axis=0
        )

        predictions = model.predict(
            image_batch, verbose=0
        )

        predicted_index = int(
            np.argmax(predictions[0])
        )

        confidence = float(
            predictions[0][predicted_index]
        ) * 100

        st.subheader("Prediction Result")

        st.success(
            f"Detected: {class_names[predicted_index]}"
        )

        st.metric(
            "Confidence",
            f"{confidence:.2f}%"
        )

        st.info(
            "Please verify the result with an "
            "agricultural expert before treatment."
        )

        st.subheader("Grad-CAM Visualization")

        heatmap = make_gradcam(
            image_array, predicted_index
        )

        fig, ax = plt.subplots(figsize=(6, 5))
        ax.imshow(image_array.astype(np.uint8))
        ax.imshow(
            heatmap,
            cmap="jet",
            alpha=0.45,
            extent=(0, 224, 224, 0)
        )
        ax.axis("off")
        ax.set_title("Grad-CAM Heatmap")

        st.pyplot(fig)
        plt.close(fig)
