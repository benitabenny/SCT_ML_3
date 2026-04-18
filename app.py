import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np

# --- 1. PAGE CONFIG & CUSTOM CSS ---
st.set_page_config(page_title="PetAI Classifier", page_icon="🐶", layout="wide")

st.markdown("""
    <style>
    .main {
        background-color: #f5f7f9;
    }
    .stButton>button {
        width: 100%;
        border-radius: 5px;
        height: 3em;
        background-color: #ff4b4b;
        color: white;
    }
    .prediction-card {
        padding: 20px;
        border-radius: 10px;
        background-color: white;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        text-align: center;
    }
    </style>
    """, unsafe_allow_html=True)

# --- 2. MODEL LOADING ---
@st.cache_resource
def load_my_model():
    class FixedDense(tf.keras.layers.Dense):
        def __init__(self, *args, **kwargs):
            kwargs.pop('quantization_config', None)
            super().__init__(*args, **kwargs)
    return tf.keras.models.load_model("model.h5", custom_objects={"Dense": FixedDense}, compile=False)

model = load_my_model()

# --- 3. DASHBOARD LAYOUT ---
st.title("🐾 PetAI: Cat vs Dog Classifier")
st.write("An advanced deep learning tool for pet identification.")

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📤 Upload Image")
    uploaded_file = st.file_uploader("Drop your pet photo here...", type=["jpg", "jpeg", "png"])
    
    if uploaded_file:
        image = Image.open(uploaded_file).convert('RGB')
        st.image(image, caption='Preview', use_container_width=True)

with col2:
    st.subheader("🔍 Analysis Result")
    if uploaded_file:
        with st.spinner('Analyzing patterns...'):
            # Preprocessing
            img = image.resize((224, 224))
            img_array = np.array(img) / 255.0
            img_array = np.expand_dims(img_array, axis=0)
            
            # Prediction
            prediction = model.predict(img_array)
            confidence = prediction[0][0]
            
            # UI Logic for results
            if confidence > 0.5:
                label = "DOG"
                score = confidence
                color = "inverse" # Streamlit blue
            else:
                label = "CAT"
                score = 1 - confidence
                color = "normal" # Streamlit green
            
            # Display Metrics
            st.metric(label="Detected Species", value=label)
            st.write(f"**Confidence Level:** {score*100:.2f}%")
            st.progress(float(score))
            
            if score > 0.6:
                st.success(f"High confidence: This is definitely a {label.lower()}!")
            else:
                st.warning(f"Low confidence: This looks like a {label.lower()}, but I'm not entirely sure.")
    else:
        st.info("Awaiting image upload to perform analysis.")

# --- 4. FOOTER / ABOUT ---
st.divider()
with st.expander("Technical Details"):
    st.write("""
    - **Model Architecture:** CNN with MobileNetV2 Base
    - **Input Size:** 224x224 RGB
    - **Optimizer:** Adam
    - **Training Data:** 8,000+ images of cats and dogs
    """)