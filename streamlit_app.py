import os
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"

import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

# --- GÜVENLİ IMPORT ---
TF_AVAILABLE = False
try:
    import tensorflow as tf
    TF_AVAILABLE = True
except ImportError:
    pass

# --- SAYFA AYARLARI ---
st.set_page_config(page_title="Müzik Türü Segmentasyonu", layout="wide", page_icon="🎵")
st.title("🎵 Müzik Türü Segmentasyonu (Clustering)")
st.markdown("#### ML ve DL Modelleri ile Sarki Kümeleme")

# --- ASSET YÜKLEME ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def find_file(filename, dirs=None):
    """Search for a file in multiple directories, preferring models folder."""
    if dirs is None:
        dirs = [os.path.join(BASE_DIR, 'models'), BASE_DIR]
    for d in dirs:
        path = os.path.join(d, filename)
        if os.path.exists(path):
            return path
    return None

DATA_PATH = find_file('Spotify-2000.csv')

@st.cache_resource
def load_assets():
    ml_model = None
    dl_model = None
    dl_kmeans = None
    features = None

    ml_path = find_file('best_model.pkl')
    if ml_path:
        ml_model = joblib.load(ml_path)

    feat_path = find_file('features.pkl')
    if feat_path:
        features = joblib.load(feat_path)

    dl_km_path = find_file('dl_kmeans.pkl')
    if dl_km_path:
        dl_kmeans = joblib.load(dl_km_path)

    if TF_AVAILABLE:
        dl_path = find_file('dl_model.keras')
        if dl_path:
            try:
                dl_model = tf.keras.models.load_model(dl_path)
            except Exception:
                pass

    return ml_model, dl_model, dl_kmeans, features

@st.cache_data
def load_data_for_ui():
    """Load data to extract categorical values for UI selection."""
    if DATA_PATH and os.path.exists(DATA_PATH):
        try:
            return pd.read_csv(DATA_PATH, encoding='utf-8-sig')
        except Exception:
            return pd.read_csv(DATA_PATH, encoding='latin-1')
    return None

@st.cache_resource
def build_preprocessor():
    """Rebuild the preprocessing pipeline from the training data."""
    data = load_data_for_ui()
    if data is not None:
        # Remove high-cardinality ID-like columns
        for col in data.columns:
            if data[col].nunique() == len(data) and data[col].dtype == 'object':
                data.drop(col, axis=1, inplace=True)

        # Select only numeric columns (same as notebook training)
        X_numeric = data.select_dtypes(include=[np.number])

        # Outlier clipping (same as notebook: 10%-90%)
        num_cols = X_numeric.columns.tolist()
        for col in num_cols:
            lower = X_numeric[col].quantile(0.10)
            upper = X_numeric[col].quantile(0.90)
            X_numeric[col] = np.clip(X_numeric[col], lower, upper)

        pipeline = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        pipeline.fit(X_numeric)
        return pipeline, list(X_numeric.columns)
    return None, None

ml_model, dl_model, dl_kmeans, features = load_assets()
preprocessor, numeric_features = build_preprocessor()
df_raw = load_data_for_ui()

# --- SIDEBAR INPUT ---
st.sidebar.header("🎶 Sarki Özellikleri")

input_data = {}

# Handle UI Logic: Use categorical dropdowns for Artist and Genre if data is available
if df_raw is not None:
    if 'Artist' in df_raw.columns:
        artists = sorted(df_raw['Artist'].unique().tolist())
        input_data['Artist'] = st.sidebar.selectbox('Sarki Sanatçisi', artists)
    
    if 'Top Genre' in df_raw.columns:
        genres = sorted(df_raw['Top Genre'].unique().tolist())
        input_data['Top Genre'] = st.sidebar.selectbox('Müzik Türü (Genre)', genres)
    
    if 'Title' in df_raw.columns:
        input_data['Title'] = st.sidebar.text_input('Sarki Adi', 'My Favorite Song')

# Handle Numeric Features based on training
if numeric_features:
    st.sidebar.markdown("---")
    for feat in numeric_features:
        feat_lower = feat.lower()
        if 'year' in feat_lower:
            input_data[feat] = st.sidebar.number_input(feat, min_value=1950, max_value=2025, value=2010)
        elif 'bpm' in feat_lower or 'beats' in feat_lower:
            input_data[feat] = st.sidebar.slider(feat, 50, 250, 120)
        elif 'energy' in feat_lower:
            input_data[feat] = st.sidebar.slider(feat, 0, 100, 70)
        elif 'danceability' in feat_lower:
            input_data[feat] = st.sidebar.slider(feat, 0, 100, 60)
        elif 'loudness' in feat_lower:
            input_data[feat] = st.sidebar.slider(feat, -30, 0, -8)
        elif 'liveness' in feat_lower:
            input_data[feat] = st.sidebar.slider(feat, 0, 100, 15)
        elif 'valence' in feat_lower:
            input_data[feat] = st.sidebar.slider(feat, 0, 100, 50)
        elif 'duration' in feat_lower or 'length' in feat_lower:
            input_data[feat] = st.sidebar.number_input(feat, min_value=60, max_value=600, value=210)
        elif 'acousticness' in feat_lower:
            input_data[feat] = st.sidebar.slider(feat, 0, 100, 20)
        elif 'speechiness' in feat_lower:
            input_data[feat] = st.sidebar.slider(feat, 0, 100, 5)
        elif 'popularity' in feat_lower:
            input_data[feat] = st.sidebar.slider(feat, 0, 100, 80)
        else:
            input_data[feat] = st.sidebar.number_input(feat, value=0.0)
else:
    st.warning("Model veya özellik dosyasi bulunamadi. Lütfen notebook'u çalistirin.")

# --- Küme Açiklamalari ---
cluster_descriptions = {
    0: "Yüksek enerjili ve dans edilebilir parçalar",
    1: "Akustik ve sakin müzik parçalari",
    2: "Orta tempolu, dengeli parçalar",
    3: "Yüksek popülerlik ve düsük akustiklik",
    4: "Düsük enerjili, yavas tempolu parçalar",
}

if st.sidebar.button("🔍 Küme Tahmin Et") and numeric_features:
    st.markdown("---")
    
    # Prepare data for prediction (only numeric features used in training)
    df_in = pd.DataFrame([input_data])
    df_numeric_input = df_in[numeric_features]

    if preprocessor is None:
        st.error("Preprocessing pipeline olusturulamadi!")
    else:
        # Preprocess input using the same pipeline as training
        X_scaled = preprocessor.transform(df_numeric_input)

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("🤖 ML Sonucu (KMeans)")
            if ml_model:
                try:
                    pred = ml_model.predict(X_scaled)[0]
                    st.success(f"**Küme: {pred}**")
                    desc = cluster_descriptions.get(pred, "Bu küme hakkinda detayli analiz yapilmalidir.")
                    st.caption(f"💡 {desc}")
                except Exception as e:
                    st.error(f"ML Hatasi: {e}")
            else:
                st.warning("ML modeli bulunamadi.")

        with col2:
            st.subheader("🧠 DL Sonucu (Autoencoder + KMeans)")
            if dl_model and dl_kmeans:
                try:
                    embeddings = dl_model.predict(X_scaled, verbose=0)
                    dl_pred = dl_kmeans.predict(embeddings)[0]
                    st.info(f"**Küme: {dl_pred}**")
                    desc_dl = cluster_descriptions.get(dl_pred, "Bu küme hakkinda detayli analiz yapilmalidir.")
                    st.caption(f"💡 {desc_dl}")
                except Exception as e:
                    st.error(f"DL Hatasi: {e}")
            else:
                st.warning("DL Modeli veya DL-KMeans bulunamadi.")

        st.write("### 📋 Girdi Özeti")
        # Display full info including categorical selection
        st.table(df_in)
