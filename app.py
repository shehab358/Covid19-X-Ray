import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image


st.title("Covid-19 X-Ray Classifier") 
classes = ['Covid-19', 'Normal', 'Viral Pneumonia']

@st.cache_resource
def load_model():
    return tf.keras.models.load_model('covid.keras')

model = load_model()


st.write("Upload a chest X-ray image to classify it as Covid-19, Normal, or Viral Pneumonia.")

uploaded_file = st.file_uploader("Upload X-Ray Image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    img = Image.open(uploaded_file)
    st.image(img, caption='Uploaded X-Ray Image.')
    img_rgb = img.convert('RGB')
    img_resized = img_rgb.resize((224, 224))
    img_arr = image.img_to_array(img_resized) / 255
    img_expanded = np.expand_dims(img_arr, axis=0)  
        
    if st.button('Analyze'):
        st.write("Classifying...")
        predictions = model.predict(img_expanded)
        pred_index = np.argmax(predictions)
        predicted_class = classes[pred_index]
        confidence = predictions[0][pred_index]
        
        st.subheader(f"Prediction Result: {predicted_class}")
        st.write(f"Confidence: {confidence:.2f}")

       