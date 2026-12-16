# 🌱 AgroSense AI — Smart Crop Recommendation System

An end-to-end Machine Learning web application that recommends the most suitable crop based on soil nutrients (N, P, K, pH) and local climate conditions (temperature, humidity, rainfall).

## 🚀 Features
- **High-Accuracy ML Model:** Random Forest Classifier trained on 2,200 agricultural samples across 22 crops, achieving **99.55% test accuracy**.
- **Interactive Web Dashboard:** Built with Streamlit featuring a **Light/Dark Mode** switch and **Quick Demo Presets** for instant testing.
- **Top-3 Crop Recommendations:** Displays the best crop match alongside confidence bars for the top 3 suitable crops and tailored agronomy notes.
- **Field vs. Ideal Comparison:** Compares entered temperature, humidity, soil pH, and rainfall against the dataset's ideal average for the recommended crop.
- **Parameter Guide:** Built-in reference explaining the agricultural role of all 7 soil and climate inputs.

## 🛠️ Tech Stack
- **Language:** Python
- **Machine Learning & Data:** `scikit-learn`, `pandas`, `numpy`, `joblib`
- **Web Interface & Backend:** `streamlit`

## 📂 Project Structure
```text
├── data/
│   └── Crop_recommendation.csv
├── models/
│   └── crop_model.pkl
├── train_model.py
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## 💻 Run Locally
1. Clone the repository:
   ```bash
   git clone https://github.com/krishnaladia/agrosense-cropsense-recommendation.git
   cd <agrosense-cropsense-recommendation>
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. *(Optional)* Retrain the model:
   ```bash
   python train_model.py
   ```
4. Launch the web application:
   ```bash
   streamlit run app.py
   ```