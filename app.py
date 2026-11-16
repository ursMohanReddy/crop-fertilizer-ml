import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Crop and Fertilizer Advisor", layout="centered")

@st.cache_resource
def load_models():
    crop = joblib.load("models/crop_model.pkl")
    fert = joblib.load("models/fertilizer_model.pkl")
    return crop, fert

crop_model, fert_model = load_models()

st.title("Crop Prediction and Fertilizer Recommendation")
st.caption("ML project: Random Forest for crop, Logistic Regression for fertilizer")

tab1, tab2 = st.tabs(["Crop Prediction", "Fertilizer Recommendation"])

# ---------------- TAB 1: CROP ----------------
with tab1:
    st.subheader("Enter soil and weather values")
    c1, c2 = st.columns(2)
    with c1:
        N = st.slider("Nitrogen (N)", 0, 140, 90)
        P = st.slider("Phosphorus (P)", 5, 145, 42)
        K = st.slider("Potassium (K)", 5, 205, 43)
        ph = st.slider("Soil pH", 3.5, 10.0, 6.5, 0.1)
    with c2:
        temperature = st.slider("Temperature (C)", 8.0, 44.0, 21.0, 0.5)
        humidity = st.slider("Humidity (%)", 14.0, 100.0, 82.0, 0.5)
        rainfall = st.slider("Rainfall (mm)", 20.0, 300.0, 200.0, 1.0)

    if st.button("Predict Crop"):
        row = pd.DataFrame([{
            "N": N, "P": P, "K": K, "temperature": temperature,
            "humidity": humidity, "ph": ph, "rainfall": rainfall
        }])
        probs = crop_model.predict_proba(row)[0]
        classes = crop_model.classes_
        top3 = sorted(zip(classes, probs), key=lambda x: x[1], reverse=True)[:3]

        st.success("Recommended crop: " + top3[0][0].upper())
        st.write("Top 3 matches:")
        for name, p in top3:
            st.write(f"{name}: {p * 100:.1f}%")
            st.progress(float(p))

# ---------------- TAB 2: FERTILIZER ----------------
with tab2:
    st.subheader("Enter field details")
    soil_types = ["Sandy", "Loamy", "Black", "Red", "Clayey"]
    crop_types = ["Barley", "Cotton", "Ground Nuts", "Maize", "Millets", "Oil seeds",
                  "Paddy", "Pulses", "Sugarcane", "Tobacco", "Wheat"]

    c1, c2 = st.columns(2)
    with c1:
        soil = st.selectbox("Soil Type", soil_types)
        crop_t = st.selectbox("Crop Type", crop_types)
        temp2 = st.slider("Temperature (C)", 20, 45, 30, key="f_temp")
        hum2 = st.slider("Humidity (%)", 30, 80, 60, key="f_hum")
    with c2:
        moist = st.slider("Soil Moisture (%)", 20, 70, 40)
        n2 = st.slider("Nitrogen", 0, 45, 20, key="f_n")
        k2 = st.slider("Potassium", 0, 20, 5, key="f_k")
        p2 = st.slider("Phosphorous", 0, 45, 20, key="f_p")

    if st.button("Recommend Fertilizer"):
        row = pd.DataFrame([{
            "Temparature": temp2, "Humidity": hum2, "Moisture": moist,
            "Nitrogen": n2, "Potassium": k2, "Phosphorous": p2,
            "Soil Type": soil, "Crop Type": crop_t
        }])
        pred = fert_model.predict(row)[0]
        st.success("Recommended fertilizer: " + pred)

st.divider()
st.caption("Training data: real Kaggle samples augmented to 10,000 rows with synthetic data.")
