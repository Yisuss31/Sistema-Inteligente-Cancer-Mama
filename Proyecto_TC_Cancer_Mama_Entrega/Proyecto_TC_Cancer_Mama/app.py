"""Interfaz demostrativa Streamlit para el sistema de apoyo a la decisión."""
from pathlib import Path
import sys
import streamlit as st
import numpy as np
import joblib
from sklearn.datasets import load_breast_cancer
sys.path.insert(0, str(Path(__file__).resolve().parent/"src"))
from fuzzy_system import fuzzy_decision

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT/"models"/"optimized_model.joblib"
st.set_page_config(page_title="SISD - Riesgo mamario", page_icon="🧬")
st.title("Sistema Inteligente de Soporte a la Decisión")
st.subheader("Demostración académica: clasificación y lógica difusa")
st.warning("No es una herramienta médica ni sustituye una evaluación profesional.")
if not MODEL_PATH.exists():
    st.error("Primero ejecute: python src/train.py")
    st.stop()

bundle = joblib.load(MODEL_PATH)
model, features = bundle["model"], bundle["features"]
data = load_breast_cancer(as_frame=True)
defaults = data.data[features].median()
st.write("Introduzca valores de características del conjunto Wisconsin Diagnostic.")
values = {}
cols = st.columns(2)
for i, feature in enumerate(features):
    with cols[i % 2]:
        values[feature] = st.number_input(feature, value=float(defaults[feature]),
                                          format="%.5f")
if st.button("Evaluar caso de demostración", type="primary"):
    row = np.array([[values[f] for f in features]])
    probability = float(model.predict_proba(row)[0, 1])
    uncertainty = float(1 - abs(probability - 0.5)*2)
    fuzzy = fuzzy_decision(probability, uncertainty)
    st.metric("Probabilidad estimada de malignidad", f"{probability:.1%}")
    st.metric("Incertidumbre aproximada", f"{uncertainty:.1%}")
    st.metric("Prioridad difusa", fuzzy["priority"])
    st.progress(min(100, int(fuzzy["priority_score"])))
    st.write(fuzzy["recommendation"])
    st.caption("La incertidumbre aquí se aproxima por cercanía de la probabilidad a 0.5; "
               "no equivale a una medida clínica calibrada.")
