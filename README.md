
# Automated Plant Disease Detection Using Deep Learning

## Project Overview
This project uses EfficientNetB0 transfer learning to classify plant leaf images into 15 categories covering pepper, potato and tomato diseases.

## Technologies
- Python
- TensorFlow / Keras
- EfficientNetB0
- Streamlit
- NumPy
- Matplotlib
- Scikit-learn

## Features
- Plant leaf image upload
- Disease classification
- Prediction confidence
- Grad-CAM explainability
- General disease information and care recommendations
- Confusion matrix and classification report

## Supported Classes
The model supports 15 classes:
- Pepper: bacterial spot and healthy
- Potato: early blight, late blight and healthy
- Tomato: bacterial spot, early blight, late blight, leaf mold,
  Septoria leaf spot, spider mites, target spot,
  yellow leaf curl virus, mosaic virus and healthy

## Run Locally

Install dependencies:

    pip install -r requirements.txt

Start the application:

    streamlit run app.py

## Model Evaluation

Place independent test images in the test_data folder,
organised into the 15 class folders.

Run:

    python evaluate.py

The evaluation generates:
- Classification report
- Confusion matrix
- Test accuracy

## Important Note
Predictions are for educational purposes and should be verified
by an agricultural expert before treatment decisions.
