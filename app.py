import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import streamlit as st
import numpy as np
from PIL import Image
import librosa
import librosa.display
import matplotlib.pyplot as plt
import io
import joblib
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(page_title="Baby Classifier", layout="wide")

BASE = os.path.dirname(os.path.abspath(__file__))
AUDIO_MODEL_PATH = os.path.join(BASE, "best_baby_cry_model_v2.pkl")

AUDIO_LABELS = ["belly pain", "cold_hot", "discomfort", "hungry", "tired"]

@st.cache_resource
def load_audio_model():
    try:
        model_data = joblib.load(AUDIO_MODEL_PATH)
        return model_data['best_model'], model_data['scaler'], model_data['label_encoder']
    except:
        return None, None, None

audio_model, audio_scaler, audio_le = load_audio_model()

def extract_audio_features(audio_bytes, sr=22050, duration=3):
    try:
        y, sr = librosa.load(io.BytesIO(audio_bytes), sr=sr, duration=duration, mono=True)
        y = librosa.util.fix_length(y, size=int(sr * duration))
        
        features = []
        
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        mfccs_delta = librosa.feature.delta(mfccs)
        mfccs_delta2 = librosa.feature.delta(mfccs, order=2)
        
        for mfcc_set in [mfccs, mfccs_delta, mfccs_delta2]:
            features.extend([np.mean(mfcc_set, axis=1), np.std(mfcc_set, axis=1), np.max(mfcc_set, axis=1), np.min(mfcc_set, axis=1)])
        
        spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
        spectral_bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
        spectral_contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
        spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
        zero_crossing_rate = librosa.feature.zero_crossing_rate(y)
        
        for feature in [spectral_centroid, spectral_bandwidth, spectral_rolloff, zero_crossing_rate]:
            features.extend([np.mean(feature), np.std(feature), np.max(feature), np.min(feature)])
        
        features.extend([np.mean(spectral_contrast, axis=1), np.std(spectral_contrast, axis=1)])
        
        chroma = librosa.feature.chroma_stft(y=y, sr=sr)
        features.extend([np.mean(chroma, axis=1), np.std(chroma, axis=1)])
        
        tonnetz = librosa.feature.tonnetz(y=librosa.effects.harmonic(y), sr=sr)
        features.extend([np.mean(tonnetz, axis=1), np.std(tonnetz, axis=1)])
        
        tempo, beats = librosa.beat.beat_track(y=y, sr=sr)
        features.append(tempo)
        
        rms_energy = librosa.feature.rms(y=y)
        features.extend([np.mean(rms_energy), np.std(rms_energy), np.max(rms_energy), np.min(rms_energy)])
        
        pitches, magnitudes = librosa.piptrack(y=y, sr=sr, threshold=0.1)
        pitch_values = []
        for t in range(pitches.shape[1]):
            index = magnitudes[:, t].argmax()
            pitch = pitches[index, t]
            if pitch > 0:
                pitch_values.append(pitch)
        
        if len(pitch_values) > 0:
            features.extend([np.mean(pitch_values), np.std(pitch_values), np.max(pitch_values), np.min(pitch_values)])
        else:
            features.extend([0, 0, 0, 0])
        
        feature_vector = []
        for f in features:
            if isinstance(f, np.ndarray):
                feature_vector.extend(f.flatten())
            else:
                feature_vector.append(f)
        
        return np.array(feature_vector, dtype=np.float32).reshape(1, -1), (y, sr)
    except Exception as e:
        st.error(f"Error: {e}")
        return None, (None, None)

st.sidebar.title("🍼 Baby Health Classifier")
st.sidebar.write("---")

st.sidebar.subheader("Model Status")

if audio_model is not None:
    st.sidebar.success("✅ Audio Model Loaded")
else:
    st.sidebar.error("❌ Audio Model Failed")

st.title("🔊 Baby Cry Audio Classification")
st.write("Upload baby cry audio to identify the need")

uploaded_audio = st.file_uploader("Upload audio", type=["wav", "mp3", "flac", "m4a", "ogg"])

if uploaded_audio:
    audio_bytes = uploaded_audio.read()
    st.audio(audio_bytes)
    
    features, (y, sr) = extract_audio_features(audio_bytes)
    
    if features is not None:
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.subheader("Waveform")
            fig, ax = plt.subplots(figsize=(8, 3))
            librosa.display.waveshow(y, sr=sr, ax=ax, color='#1f77b4')
            ax.set_xlabel("Time (s)")
            st.pyplot(fig, use_container_width=True)
            plt.close()
        
        features_scaled = audio_scaler.transform(features)
        probs = audio_model.predict_proba(features_scaled)[0]
        idx = np.argmax(probs)
        pred = AUDIO_LABELS[idx]
        confidence = probs[idx]
        
        st.success(f"### 🎯 Prediction: **{pred.upper()}**")
        st.metric("Confidence", f"{confidence:.1%}")
        
        st.subheader("Confidence Scores")
        st.bar_chart({AUDIO_LABELS[i]: float(probs[i]) for i in range(len(probs))})
        
        with st.expander("View All Probabilities"):
            for i, label in enumerate(AUDIO_LABELS):
                st.write(f"**{label}**: {probs[i]:.2%}")
else:
    st.info("👆 Upload an audio file")

st.write("---")
st.caption("🍼 AI-Powered Baby Illness and Disease Monitor")
