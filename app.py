import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Page configuration
st.set_page_config(
    page_title="AgroSense AI | Smart Crop Recommendation",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load model and dataset
@st.cache_resource
def load_model():
    return joblib.load("models/crop_model.pkl")

@st.cache_data
def load_data():
    return pd.read_csv("data/Crop_recommendation.csv")

model = load_model()
df = load_data()

# Initialize theme state
if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = True

# Sidebar: Theme Button + Demo Presets
with st.sidebar:
    btn_label = "☀️ Switch to Light Mode" if st.session_state.dark_mode else "🌙 Switch to Dark Mode"
    if st.button(btn_label, width="stretch"):
        st.session_state.dark_mode = not st.session_state.dark_mode
        st.rerun()
    st.divider()

    dark_mode = st.session_state.dark_mode

    st.header("🎛️ Quick Demo Presets")
    preset = st.radio(
        "Load sample field conditions:",
        (
            "Custom Input",
            "Wet / High Rainfall (Rice)",
            "Dry / Cool (Chickpea)",
            "Highland / Acidic (Coffee)",
            "Coastal / Humid (Coconut)",
            "Warm / High Nitrogen (Cotton)",
        ),
    )

    presets = {
        "Custom Input": (50, 50, 50, 25.0, 70.0, 6.5, 100.0),
        "Wet / High Rainfall (Rice)": (90, 42, 43, 21.0, 82.0, 6.5, 203.0),
        "Dry / Cool (Chickpea)": (40, 72, 77, 17.0, 17.0, 7.5, 88.0),
        "Highland / Acidic (Coffee)": (101, 20, 30, 25.5, 58.0, 6.8, 158.0),
        "Coastal / Humid (Coconut)": (22, 17, 30, 27.4, 95.0, 5.9, 175.0),
        "Warm / High Nitrogen (Cotton)": (118, 46, 20, 24.0, 80.0, 6.9, 80.0),
    }
    d_N, d_P, d_K, d_temp, d_hum, d_ph, d_rain = presets[preset]

# Dynamic Theme CSS
if dark_mode:
    app_bg = "#0e1117"
    sidebar_bg = "#161b22"
    text_color = "#f0f6fc"
    card_bg = "linear-gradient(135deg, #0f2e22 0%, #1b4332 100%)"
    card_crop_color = "#95d5b2"
    card_label_color = "#b7e4c7"
    tip_bg = "rgba(82, 183, 136, 0.14)"
    bar_bg = "rgba(255, 255, 255, 0.12)"
else:
    app_bg = "#f8faf9"
    sidebar_bg = "#edf3ef"
    text_color = "#1b2620"
    card_bg = "linear-gradient(135deg, #e8f5e9 0%, #d8f3dc 100%)"
    card_crop_color = "#1b4332"
    card_label_color = "#2d6a4f"
    tip_bg = "rgba(64, 145, 108, 0.12)"
    bar_bg = "rgba(0, 0, 0, 0.1)"

st.markdown(f"""
<style>
    .stApp {{
        background-color: {app_bg};
        color: {text_color};
    }}
    [data-testid="stSidebar"] {{
        background-color: {sidebar_bg};
    }}
    h1, h2, h3, h4, p, label, span, div {{
        color: {text_color};
    }}
    .hero-banner {{
        background: linear-gradient(135deg, #1b4332 0%, #2d6a4f 60%, #40916c 100%);
        padding: 1.8rem 2rem;
        border-radius: 14px;
        margin-bottom: 1.5rem;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.15);
    }}
    .hero-banner h1 {{
        margin: 0;
        font-size: 2.1rem;
        font-weight: 700;
        color: #ffffff !important;
    }}
    .hero-banner p {{
        margin: 0.4rem 0 0 0;
        font-size: 1.02rem;
        color: #d8f3dc !important;
    }}
    .result-card {{
        background: {card_bg};
        border: 1px solid #52b788;
        border-radius: 14px;
        padding: 1.5rem;
        text-align: center;
        margin-bottom: 1rem;
    }}
    .result-label {{
        font-size: 0.9rem;
        letter-spacing: 1px;
        text-transform: uppercase;
        color: {card_label_color} !important;
        font-weight: 600;
    }}
    .result-crop {{
        font-size: 2.2rem;
        font-weight: 800;
        color: {card_crop_color} !important;
        margin: 0.2rem 0;
    }}
    .result-conf {{
        display: inline-block;
        background-color: #2d6a4f;
        color: #ffffff !important;
        padding: 0.25rem 0.85rem;
        border-radius: 999px;
        font-size: 0.9rem;
        font-weight: 600;
        margin-top: 0.3rem;
    }}
    .tip-box {{
        background-color: {tip_bg};
        border-left: 4px solid #52b788;
        padding: 0.85rem 1rem;
        border-radius: 6px;
        margin: 0.8rem 0 1.2rem 0;
        font-size: 0.95rem;
        color: {text_color} !important;
    }}
    .conf-row {{
        margin-bottom: 0.7rem;
    }}
    .conf-label {{
        display: flex;
        justify-content: space-between;
        font-weight: 600;
        margin-bottom: 0.25rem;
    }}
    .conf-bar-bg {{
        background-color: {bar_bg};
        border-radius: 8px;
        height: 10px;
        width: 100%;
        overflow: hidden;
    }}
    .conf-bar-fill {{
        background: linear-gradient(90deg, #40916c, #74c69d);
        height: 100%;
        border-radius: 8px;
    }}
    [data-testid="stSidebar"] .stButton > button {{
        background-color: #2d6a4f !important;
        color: #ffffff !important;
        border: none !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
    }}
    [data-testid="stSidebar"] .stButton > button p {{
        color: #ffffff !important;
    }}
    [data-testid="stSidebar"] .stButton > button:hover {{
        background-color: #1b4332 !important;
    }}
</style>
""", unsafe_allow_html=True)

# Crop metadata for richer output cards
CROP_INFO = {
    "rice": ("🌾", "Thrives in warm, humid climates with standing water and high rainfall (Kharif crop)."),
    "maize": ("🌽", "Adaptable cereal crop; grows best in well-drained fertile soil with moderate rainfall."),
    "chickpea": ("🫘", "Cool-season Rabi pulse crop; prefers dry weather and low-to-moderate moisture."),
    "kidneybeans": ("🫘", "Prefers cool temperatures, well-drained loamy soil, and moderate rainfall."),
    "pigeonpeas": ("🌱", "Drought-tolerant legume; suited for semi-arid regions with warm temperatures."),
    "mothbeans": ("🌱", "Extremely heat- and drought-resistant pulse; ideal for arid, sandy soils."),
    "mungbean": ("🫛", "Fast-growing warm-season pulse; thrives in well-drained soil and moderate humidity."),
    "blackgram": ("🫘", "Warm, humid-climate pulse crop; enriches soil nitrogen naturally."),
    "lentil": ("🥣", "Cool-season Rabi crop; grows well in low humidity and light-to-medium soils."),
    "pomegranate": ("🍎", "Prefers semi-arid climates with hot summers and cool winters; low water requirement."),
    "banana": ("🍌", "Needs warm, humid tropical weather, rich potassium soil, and consistent moisture."),
    "mango": ("🥭", "Tropical fruit tree; prefers warm temperatures with a distinct dry season for flowering."),
    "grapes": ("🍇", "Grows best in warm, dry climates with well-drained soil and high potassium."),
    "watermelon": ("🍉", "Warm-season vine crop; thrives in sandy loam soil with plenty of sunshine."),
    "muskmelon": ("🍈", "Needs hot, dry weather and high humidity during early growth for sweet fruit."),
    "apple": ("🍏", "Temperate fruit crop; requires cool winters, rich phosphorus/potassium, and good drainage."),
    "orange": ("🍊", "Subtropical citrus; thrives in warm days, cool nights, and slightly acidic-to-neutral soil."),
    "papaya": ("🥭", "Fast-growing tropical fruit; needs warm temperatures, high humidity, and frost-free climate."),
    "coconut": ("🥥", "Coastal tropical palm; thrives in high humidity, heavy rainfall, and sandy soil."),
    "cotton": ("☁️", "Warm-climate fibre crop; requires high nitrogen, plenty of sunshine, and moderate rain."),
    "jute": ("🌿", "Needs warm, very humid conditions and heavy rainfall—classic Bengal alluvial soil crop."),
    "coffee": ("☕", "Grows best in cool-to-warm highlands with high rainfall, rich nitrogen, and slightly acidic soil."),
}

# Hero Header
st.markdown("""
<div class="hero-banner">
    <h1>🌱 AgroSense AI — Smart Crop Recommendation</h1>
    <p>Precision agriculture powered by Random Forest ML • 99.55% Test Accuracy across 22 Crops</p>
</div>
""", unsafe_allow_html=True)

# Main Tabs
tab1, tab2 = st.tabs(["🌱 Crop Predictor", "ℹ️ Parameter Guide"])

with tab1:
    left_col, right_col = st.columns([1.05, 1.15], gap="large")

    with left_col:
        st.subheader("🧪 Soil Nutrients (kg/ha)")
        N = st.slider("Nitrogen (N)", 0, 150, int(d_N), help="Essential for leafy vegetative growth")
        P = st.slider("Phosphorus (P)", 0, 150, int(d_P), help="Supports root development and flowering")
        K = st.slider("Potassium (K)", 0, 210, int(d_K), help="Improves overall plant health and disease resistance")

        st.subheader("🌦️ Climate & Soil Conditions")
        c1, c2 = st.columns(2)
        with c1:
            temperature = st.slider("Temperature (°C)", 5.0, 50.0, float(d_temp), 0.5)
            ph = st.slider("Soil pH", 3.5, 9.5, float(d_ph), 0.1)
        with c2:
            humidity = st.slider("Humidity (%)", 10.0, 100.0, float(d_hum), 1.0)
            rainfall = st.slider("Rainfall (mm)", 20.0, 300.0, float(d_rain), 2.0)

        # Quick pH badge
        if ph < 6.0:
            ph_status = "🟠 Acidic Soil"
        elif ph <= 7.5:
            ph_status = "🟢 Neutral / Optimal Soil"
        else:
            ph_status = "🔵 Alkaline Soil"
        st.caption(f"Current Soil Profile: **{ph_status}** (pH {ph:.1f})")

        predict_btn = st.button("🔍 Recommend Best Crop", type="primary", width="stretch")

    with right_col:
        st.subheader("🎯 AI Recommendation")

        if predict_btn:
            input_df = pd.DataFrame(
                [[N, P, K, temperature, humidity, ph, rainfall]],
                columns=["N", "P", "K", "temperature", "humidity", "ph", "rainfall"],
            )
            probs = model.predict_proba(input_df)[0]
            classes = model.classes_
            top3_idx = np.argsort(probs)[::-1][:3]

            best_crop = classes[top3_idx[0]]
            best_conf = probs[top3_idx[0]] * 100
            emoji, tip = CROP_INFO.get(best_crop, ("🌱", "Well-suited for the entered soil and climate profile."))

            # Styled Hero Result Card
            st.markdown(f"""
            <div class="result-card">
                <div class="result-label">Best Match For Your Field</div>
                <div class="result-crop">{emoji} {best_crop.title()}</div>
                <div class="result-conf">{best_conf:.1f}% Model Confidence</div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown(f"<div class='tip-box'><strong>Agronomy Note:</strong> {tip}</div>", unsafe_allow_html=True)

            # Top 3 Confidence Bars
            st.markdown("**Top 3 Suitable Crops**")
            for idx in top3_idx:
                c_name = classes[idx]
                c_emoji = CROP_INFO.get(c_name, ("🌱", ""))[0]
                c_prob = probs[idx] * 100
                st.markdown(f"""
                <div class="conf-row">
                    <div class="conf-label">
                        <span>{c_emoji} {c_name.title()}</span>
                        <span>{c_prob:.1f}%</span>
                    </div>
                    <div class="conf-bar-bg">
                        <div class="conf-bar-fill" style="width: {max(c_prob, 2):.1f}%;"></div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

            # Compare user's inputs against the dataset's ideal average for this crop
            st.divider()
            st.markdown(f"**Your Inputs vs. Ideal Average for {best_crop.title()}**")
            crop_avg = df[df["label"] == best_crop].mean(numeric_only=True)

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Temp (°C)", f"{temperature:.1f}", f"{temperature - crop_avg['temperature']:+.1f} vs avg")
            m2.metric("Humidity (%)", f"{humidity:.0f}", f"{humidity - crop_avg['humidity']:+.1f} vs avg")
            m3.metric("Soil pH", f"{ph:.1f}", f"{ph - crop_avg['ph']:+.1f} vs avg")
            m4.metric("Rainfall (mm)", f"{rainfall:.0f}", f"{rainfall - crop_avg['rainfall']:+.0f} vs avg")
        else:
            st.markdown(
                "<div class='tip-box'>👈 Adjust the soil and climate sliders (or pick a Demo Preset from the sidebar), then click <strong>Recommend Best Crop</strong> to see your AI prediction.</div>",
                unsafe_allow_html=True,
            )

with tab2:
    st.subheader("📘 Understanding the 7 Input Parameters")
    guide_df = pd.DataFrame({
        "Parameter": ["Nitrogen (N)", "Phosphorus (P)", "Potassium (K)", "Temperature", "Humidity", "Soil pH", "Rainfall"],
        "Unit": ["kg/ha", "kg/ha", "kg/ha", "°C", "%", "0–14 scale", "mm"],
        "Role in Crop Selection": [
            "Drives leaf and stem growth; high levels favour rice, cotton, and coffee.",
            "Promotes strong roots, flowering, and seed formation.",
            "Boosts water regulation, fruit quality, and disease resistance.",
            "Determines whether tropical, subtropical, or temperate crops can survive.",
            "High humidity favours tropical/coastal crops; low humidity suits dry pulses.",
            "Controls nutrient availability; most crops prefer slightly acidic to neutral (6.0–7.5).",
            "Key separator between water-intensive crops (rice, jute) and drought-tolerant crops.",
        ],
    })
    st.table(guide_df)