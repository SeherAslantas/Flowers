
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

st.set_page_config(page_title="Flowers Recognition", page_icon="🌸")

st.title("🌸 Flowers Recognition")
st.write("Upload a flower image to predict its type.")

labels = ['daisy', 'dandelion', 'rose', 'sunflower', 'tulip']

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("flowers.keras")

model = load_model()

uploaded_file = st.file_uploader(
    "Choose a flower image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", width=300)

    img = image.resize((224, 224))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)
    predicted_class = labels[np.argmax(prediction)]
    confidence = np.max(prediction) * 100

    st.success(f"Prediction: {predicted_class}")
    st.write(f"Confidence: {confidence:.2f}%")
