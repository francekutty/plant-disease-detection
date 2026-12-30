
import os
import json
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

MODEL_PATH = "plant_disease_efficientnet_finetuned.keras"
CLASS_PATH = "class_names.json"
TEST_DIR = "test_data"

with open(CLASS_PATH, "r") as file:
    class_names = json.load(file)

model = tf.keras.models.load_model(MODEL_PATH)

test_dataset = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=(224, 224),
    batch_size=32,
    shuffle=False,
    class_names=class_names
)

y_true = np.concatenate([
    labels.numpy() for _, labels in test_dataset
])

predictions = model.predict(test_dataset)
y_pred = np.argmax(predictions, axis=1)

accuracy = accuracy_score(y_true, y_pred)

print("Test Accuracy:", round(accuracy * 100, 2), "%")
print("\nClassification Report:\n")

report = classification_report(
    y_true,
    y_pred,
    target_names=class_names,
    zero_division=0
)

print(report)

with open("classification_report.txt", "w") as file:
    file.write(report)

matrix = confusion_matrix(
    y_true,
    y_pred,
    labels=range(len(class_names))
)

fig, ax = plt.subplots(figsize=(16, 14))

display = ConfusionMatrixDisplay(
    confusion_matrix=matrix,
    display_labels=class_names
)

display.plot(
    ax=ax,
    xticks_rotation=90,
    cmap="Blues",
    colorbar=False
)

plt.title("Plant Disease Detection - Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=300)
plt.show()

print("Evaluation files saved successfully.")
