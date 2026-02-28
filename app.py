import streamlit as st
import numpy as np
import pickle
import random
from PIL import Image
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array

# ---------------- PAGE SETTINGS ----------------
st.set_page_config(page_title="Smart Crop AI", page_icon="🌾", layout="centered")

st.markdown("""
<style>
div.stButton > button {
    background-color:#2e7d32;
    color:white;
    border-radius:10px;
    height:3em;
    width:20em;
    font-size:18px;
}
</style>
""", unsafe_allow_html=True)

# ---------------- LOAD MODELS ----------------
try:
    crop_model = pickle.load(open("crop_model.pkl", "rb"))
except:
    st.error("❌ crop_model.pkl missing!")
    st.stop()

try:
    disease_model = load_model("plant_disease_model.h5")
except:
    disease_model = None
    st.warning("⚠️ plant_disease_model.h5 missing – Disease feature disabled")

# ---------------- SIDEBAR ----------------
st.sidebar.header("📢 Project")
st.sidebar.write("""
Smart India Hackathon Solution 

✔️ Crop Suggestion (ML)
✔️ Disease Detection (DL)
✔️ Yield & Profit
✔️ Govt Scheme Support
""")

st.sidebar.header("👨‍💻 Developer")
st.sidebar.write("Nilmani Singh")
st.sidebar.success("Data Science Engineering")

# ---------------- MAIN TITLE ----------------
st.title("🌾 Smart Crop Recommendation + Yield + Disease AI")

st.info("AI-powered assistant for Indian Farmers 💚")

# ---------------- INPUTS ----------------
N = st.number_input("Nitrogen (N)",0,200)
P = st.number_input("Phosphorus (P)",0,200)
K = st.number_input("Potassium (K)",0,200)
temperature = st.number_input("Temperature °C",0.0,60.0)
humidity = st.number_input("Humidity %",0.0,100.0)
ph = st.number_input("Soil pH",0.0,14.0)
rainfall = st.number_input("Rainfall mm",0.0,500.0)

# ---------------- YIELD DB ----------------
yield_data = {
    "rice":3000,"wheat":2800,"maize":2500,"chickpea":1800,
    "banana":35000,"mango":10000,"cotton":2200,"coffee":1800
}

# ---------------- FUNCTIONS ----------------
def fertilizer(N,P,K):
    s=[]
    if N<50:s.append("Urea")
    if P<50:s.append("DAP")
    if K<50:s.append("MOP")
    if not s:s.append("Soil nutrients balanced")
    return s

def predict_disease(image):
    img=image.resize((128,128))
    img=img_to_array(img)/255.0
    img=np.expand_dims(img,axis=0)
    result=disease_model.predict(img)
    index=np.argmax(result)

    classes=["Healthy","Bacterial Disease","Fungal Disease","Viral Disease"]
    return classes[index]

# ---------------- PREDICT ----------------
if st.button("Predict Best Crop"):
    data=np.array([[N,P,K,temperature,humidity,ph,rainfall]])
    crop=crop_model.predict(data)[0]

    st.success(f"🌱 Recommended Crop: {crop.upper()}")

    conf=crop_model.predict_proba(data).max()*100
    st.info(f"🤖 Confidence: {round(conf,2)}%")

    base=yield_data.get(crop,2000)
    factor=1+(0.1 if 20<temperature<35 else -0.1)
    est=int(base*factor)

    st.info(f"📊 Estimated Yield: {est} kg/hectare")

    price=random.randint(15,40)
    income=price*est
    st.success(f"💰 Expected Income: ₹{income}")

    st.subheader("🧪 Fertilizer Recommendation")
    for i in fertilizer(N,P,K):
        st.write("✔️",i)

    st.subheader("🏛️ Govt Schemes")
    st.write("✔️ PM KISAN")
    st.write("✔️ PMFBY Crop Insurance")
    st.write("✔️ Soil Health Card")
    st.write("✔️ Fertilizer Subsidy")

# ---------------- DISEASE DETECTION ----------------
st.subheader("🩺 Leaf Disease Detection (Deep Learning)")

file=st.file_uploader("Upload Leaf Image",type=["jpg","png","jpeg"])

if file and disease_model:
    img=Image.open(file)
    st.image(img,width=300)

    if st.button("Analyze Disease"):
        result=predict_disease(img)
        st.success(f"Detected: {result}")
