import gradio as gr
from skimage.io import imread
from skimage.transform import resize
from skimage.feature import hog
import numpy as np
import joblib

# Load model
model = joblib.load('svm_model.pkl')

def extract_hog_features_from_array(image, size=(128, 128)):
    # If image is RGB, convert to grayscale
    if image.ndim == 3 and image.shape[2] == 3:
        # Use luminosity method
        image = 0.299 * image[:, :, 0] + 0.587 * image[:, :, 1] + 0.114 * image[:, :, 2]
    image = resize(image, size)
    features = hog(image, pixels_per_cell=(8,8), cells_per_block=(2,2))
    return features

def predict(image):
    features = extract_hog_features_from_array(image)
    pred = model.predict([features])[0]
    prob = model.predict_proba([features])[0]
    return { "Cat": prob[0], "Dog": prob[1] }

ui = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="numpy", label="Upload Image (Cat or Dog)"),
    outputs=gr.Label(num_top_classes=2, label="Prediction"),
    title="🐈🐕 Cat vs Dog Classifier",
    description="Upload a cat or dog image and get instant classification with confidence scores! Powered by SVM and HOG features. Slick, easy, and fun!",
    theme="soft"
)

if __name__ == "__main__":
    ui.launch(share=True)
