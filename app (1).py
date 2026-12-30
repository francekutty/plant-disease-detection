
import streamlit as st
import tensorflow as tf
import numpy as np
import json
import matplotlib.pyplot as plt
from PIL import Image

# ---------------- PAGE SETTINGS ----------------
st.set_page_config(
    page_title="Plant Disease Detection",
    page_icon="🌱",
    layout="wide"
)

# ---------------- DISEASE INFORMATION ----------------
DISEASE_INFO = {
    "Pepper__bell___Bacterial_spot": (
        "Pepper - Bacterial spot",
        "A bacterial disease that can cause dark spots on leaves.",
        "Remove badly affected leaves, avoid overhead watering, "
        "and maintain good plant hygiene."
    ),
    "Pepper__bell___healthy": (
        "Pepper - Healthy",
        "No disease was identified by the model.",
        "Continue regular watering, nutrition and plant monitoring."
    ),
    "Potato___Early_blight": (
        "Potato - Early blight",
        "A fungal disease often associated with brown lesions on older leaves.",
        "Remove affected foliage, avoid wetting leaves and maintain good spacing."
    ),
    "Potato___Late_blight": (
        "Potato - Late blight",
        "A serious disease that can cause rapidly spreading dark lesions.",
        "Remove affected plant material safely and seek local agricultural advice."
    ),
    "Potato___healthy": (
        "Potato - Healthy",
        "No disease was identified by the model.",
        "Continue regular crop monitoring and good growing practices."
    ),
    "Tomato_Bacterial_spot": (
        "Tomato - Bacterial spot",
        "A bacterial disease that can produce small dark leaf spots.",
        "Remove affected leaves, avoid overhead watering and keep tools clean."
    ),
    "Tomato_Early_blight": (
        "Tomato - Early blight",
        "A fungal disease that may cause brown spots with ring-like patterns.",
        "Remove affected leaves, improve airflow and avoid wet foliage."
    ),
    "Tomato_Late_blight": (
        "Tomato - Late blight",
        "A serious disease that can cause dark, water-soaked lesions.",
        "Remove affected material and consult an agricultural expert promptly."
    ),
    "Tomato_Leaf_Mold": (
        "Tomato - Leaf mold",
        "A disease that commonly develops under humid conditions.",
        "Improve ventilation, reduce leaf wetness and monitor humidity."
    ),
    "Tomato_Septoria_leaf_spot": (
        "Tomato - Septoria leaf spot",
        "A fungal disease that causes numerous small leaf spots.",
        "Remove affected lower leaves and avoid splashing water onto foliage."
    ),
    "Tomato_Spider_mites_Two_spotted_spider_mite": (
        "Tomato - Two-spotted spider mites",
        "Spider mites can cause stippling, discoloration and leaf damage.",
        "Inspect leaf undersides and seek locally appropriate pest-management advice."
    ),
    "Tomato__Target_Spot": (
        "Tomato - Target spot",
        "A fungal disease that can produce circular lesions on leaves.",
        "Remove affected leaves and improve airflow around plants."
    ),
    "Tomato__Tomato_YellowLeaf__Curl_Virus": (
        "Tomato - Yellow leaf curl virus",
        "A viral disease associated with yellowing and curling leaves.",
        "Remove severely affected plants as advised by local agricultural experts "
        "and monitor whitefly populations."
    ),
    "Tomato__Tomato_mosaic_virus": (
        "Tomato - Tomato mosaic virus",
        "A viral disease that can cause mottling and distorted leaves.",
        "Remove infected plants as advised, disinfect tools and use clean planting material."
    ),
    "Tomato_healthy": (
        "Tomato - Healthy",
        "No disease was identified by the model.",
        "Continue regular watering, nutrition and plant monitoring."
    )
}

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model(
        "plant_disease_efficientnet_finetuned.keras"
    )

    with open("class_names.json", "r") as file:
        class_names = json.load(file)

    base = model.get_layer("efficientnetb0")

    # Grad-CAM model: final convolutional features + EfficientNet output
    grad_model = tf.keras.Model(
        inputs=base.input,
        outputs=[
            base.get_layer("top_conv").output,
            base.output
        ]
    )

    augmentation = model.get_layer("sequential")
    pooling = model.get_layer("global_average_pooling2d_3")
    dropout = model.get_layer("dropout_4")
    classifier = model.get_layer("dense_5")

    return (
        model, class_names, grad_model,
        augmentation, pooling, dropout, classifier
    )


try:
    (
        model, class_names, grad_model,
        augmentation, pooling, dropout, classifier
    ) = load_model()
except Exception as error:
    st.error("The model could not be loaded. Check the model filename and dependencies.")
    st.exception(error)
    st.stop()


# ---------------- GRAD-CAM ----------------
def generate_gradcam(image_array, class_index):

    image_batch = tf.convert_to_tensor(
        image_array[np.newaxis, ...],
        dtype=tf.float32
    )

    processed_image = augmentation(
        image_batch, training=False
    )

    with tf.GradientTape() as tape:
        conv_outputs, base_outputs = grad_model(
            processed_image, training=False
        )

        x = pooling(base_outputs)
        x = dropout(x, training=False)
        predictions = classifier(x)

        score = predictions[:, class_index]

    gradients = tape.gradient(score, conv_outputs)

    if gradients is None:
        raise ValueError("Could not calculate Grad-CAM gradients.")

    weights = tf.reduce_mean(
        gradients, axis=(0, 1, 2)
    )

    heatmap = tf.reduce_sum(
        conv_outputs[0] * weights,
        axis=-1
    )

    heatmap = tf.maximum(heatmap, 0)
    heatmap = heatmap / (
        tf.reduce_max(heatmap) + 1e-10
    )

    return heatmap.numpy()


# ---------------- USER INTERFACE ----------------
st.title("🌱 Plant Disease Detection")
st.write(
    "An AI-powered plant leaf classification system "
    "using EfficientNetB0 and Grad-CAM."
)

st.info(
    "Supported categories: 15 pepper, potato and tomato leaf classes."
)

uploaded_file = st.file_uploader(
    "Upload a plant leaf image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    try:
        image = Image.open(uploaded_file).convert("RGB")

        st.image(
            image,
            caption="Uploaded plant leaf",
            width=400
        )

        if st.button("Detect Plant Disease", type="primary"):

            with st.spinner("Analysing the leaf image..."):

                resized_image = image.resize((224, 224))
                image_array = np.asarray(
                    resized_image, dtype=np.float32
                )

                predictions = model.predict(
                    image_array[np.newaxis, ...],
                    verbose=0
                )[0]

                predicted_index = int(np.argmax(predictions))
                confidence = float(
                    predictions[predicted_index] * 100
                )

                disease_key = class_names[predicted_index]

                title, description, recommendation = DISEASE_INFO.get(
                    disease_key,
                    (
                        disease_key,
                        "The model identified this category.",
                        "Consult an agricultural expert for suitable next steps."
                    )
                )

                st.subheader("Prediction result")
                st.success(title)

                col1, col2 = st.columns(2)

                with col1:
                    st.metric(
                        "Model confidence",
                        f"{confidence:.2f}%"
                    )

                with col2:
                    st.metric(
                        "Predicted class",
                        f"{predicted_index + 1} / {len(class_names)}"
                    )

                st.progress(min(confidence / 100, 1.0))

                if confidence < 60:
                    st.warning(
                        "Low confidence: the prediction may be unreliable. "
                        "Try a clearer leaf image."
                    )
                elif confidence < 80:
                    st.info(
                        "Moderate confidence. Verify the result before "
                        "making crop-management decisions."
                    )

                st.write("**About this prediction**")
                st.write(description)

                st.write("**General care recommendation**")
                st.write(recommendation)

                st.caption(
                    "This is an AI prediction, not a confirmed diagnosis. "
                    "Consult an agricultural expert before treatment decisions."
                )

                # Grad-CAM visualization
                st.subheader("Grad-CAM Explainability")

                try:
                    heatmap = generate_gradcam(
                        image_array, predicted_index
                    )

                    fig, ax = plt.subplots(figsize=(7, 6))
                    ax.imshow(image_array.astype(np.uint8))
                    ax.imshow(
                        heatmap,
                        cmap="jet",
                        alpha=0.40,
                        extent=(0, 224, 224, 0)
                    )
                    ax.set_title("Grad-CAM: Model attention")
                    ax.axis("off")

                    st.pyplot(fig)
                    plt.close(fig)

                    st.caption(
                        "Highlighted areas indicate image regions "
                        "that contributed to the model's prediction."
                    )

                except Exception as grad_error:
                    st.warning(
                        "Prediction succeeded, but Grad-CAM could not be generated."
                    )
                    st.exception(grad_error)

                # Top three predictions
                st.subheader("Other possible classes")

                top_indices = np.argsort(predictions)[-3:][::-1]

                for index in top_indices:
                    st.write(
                        f"**{class_names[index]}** — "
                        f"{predictions[index] * 100:.2f}%"
                    )

    except Exception as error:
        st.error("Unable to process this image.")
        st.exception(error)

st.divider()
st.caption(
    "Plant Disease Detection | Deep Learning | EfficientNetB0 | Grad-CAM"
)
