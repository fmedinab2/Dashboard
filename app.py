import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Tamizaje de Riesgo de Diabetes / Prediabetes",
    layout="wide"
)

@st.cache_resource
def load_artifact():
    return joblib.load("modelo_diabetes_ganador.joblib")

def clean_features(df_in: pd.DataFrame) -> pd.DataFrame:
    out = df_in.copy()
    out["BMI"] = out["BMI"].clip(lower=10, upper=70)
    return out

artifact = load_artifact()
model = artifact["model"]
threshold = artifact["threshold"]
metrics = artifact["test_metrics"]
cm = artifact["test_cm"]

st.title("Clasificador de Riesgo de Diabetes / Prediabetes")
st.caption(
    f"Modelo ganador: HistGradientBoostingClassifier (umbral de decisión en validación: {threshold:.3f}) | "
    "Métrica principal: F1-score Clase 1"
)

# 4.1 Matriz de confusión y métricas del modelo ganador en datos de prueba
st.header("1. Desempeño del Modelo Ganador en Conjunto de Prueba")

c1, c2, c3, c4 = st.columns(4)
c1.metric("F1-score (Clase 1)", f"{metrics['f1_1']:.4f}")
c2.metric("AUC-ROC", f"{metrics['auc_roc']:.4f}")
c3.metric("Precisión (Clase 1)", f"{metrics['precision_1']:.4f}")
c4.metric("Recall (Clase 1)", f"{metrics['recall_1']:.4f}")

c5, c6, c7, c8 = st.columns(4)
c5.metric("Exactitud", f"{metrics['accuracy']:.4f}")
c6.metric("Precisión (Clase 0)", f"{metrics['precision_0']:.4f}")
c7.metric("Recall (Clase 0)", f"{metrics['recall_0']:.4f}")
c8.metric("F1-score (Clase 0)", f"{metrics['f1_0']:.4f}")

st.subheader("Matriz de Confusión (Datos de Prueba)")
cm_df = pd.DataFrame(
    cm,
    index=["Real 0 (Sin diabetes)", "Real 1 (Prediabetes/Diabetes)"],
    columns=["Predicho 0", "Predicho 1"]
)
st.dataframe(cm_df, use_container_width=True)

# 4.2 Formulario para ingresar los 21 atributos y obtener predicción + probabilidad
st.header("2. Estimación Individual a partir de Encuesta de Salud")

with st.form("formulario_paciente"):
    col_a, col_b, col_c = st.columns(3)

    with col_a:
        HighBP = st.selectbox("Presión arterial alta (HighBP)", [0, 1], format_func=lambda x: "No (0)" if x == 0 else "Sí (1)")
        HighChol = st.selectbox("Colesterol alto (HighChol)", [0, 1], format_func=lambda x: "No (0)" if x == 0 else "Sí (1)")
        CholCheck = st.selectbox("Control de colesterol en 5 años (CholCheck)", [0, 1], index=1, format_func=lambda x: "No (0)" if x == 0 else "Sí (1)")
        BMI = st.number_input("Índice de Masa Corporal - BMI", min_value=10.0, max_value=98.0, value=28.0, step=0.1)
        Smoker = st.selectbox("Fumador de al menos 100 cigarrillos (Smoker)", [0, 1], format_func=lambda x: "No (0)" if x == 0 else "Sí (1)")
        Stroke = st.selectbox("Antecedente de accidente cerebrovascular (Stroke)", [0, 1], format_func=lambda x: "No (0)" if x == 0 else "Sí (1)")
        HeartDiseaseorAttack = st.selectbox("Enfermedad coronaria o infarto (HeartDiseaseorAttack)", [0, 1], format_func=lambda x: "No (0)" if x == 0 else "Sí (1)")

    with col_b:
        PhysActivity = st.selectbox("Actividad física fuera del trabajo (PhysActivity)", [0, 1], index=1, format_func=lambda x: "No (0)" if x == 0 else "Sí (1)")
        Fruits = st.selectbox("Consume fruta al menos 1 vez al día (Fruits)", [0, 1], index=1, format_func=lambda x: "No (0)" if x == 0 else "Sí (1)")
        Veggies = st.selectbox("Consume verduras al menos 1 vez al día (Veggies)", [0, 1], index=1, format_func=lambda x: "No (0)" if x == 0 else "Sí (1)")
        HvyAlcoholConsump = st.selectbox("Consumo elevado de alcohol (HvyAlcoholConsump)", [0, 1], format_func=lambda x: "No (0)" if x == 0 else "Sí (1)")
        AnyHealthcare = st.selectbox("Cobertura de salud (AnyHealthcare)", [0, 1], index=1, format_func=lambda x: "No (0)" if x == 0 else "Sí (1)")
        NoDocbcCost = st.selectbox("No pudo ir al médico por costo (NoDocbcCost)", [0, 1], format_func=lambda x: "No (0)" if x == 0 else "Sí (1)")
        GenHlth = st.slider("Salud general (GenHlth: 1=Excelente a 5=Mala)", min_value=1, max_value=5, value=3)

    with col_c:
        MentHlth = st.slider("Días de mala salud mental en últimos 30 días (MentHlth)", min_value=0, max_value=30, value=0)
        PhysHlth = st.slider("Días de mala salud física en últimos 30 días (PhysHlth)", min_value=0, max_value=30, value=0)
        DiffWalk = st.selectbox("Dificultad grave para caminar o subir escaleras (DiffWalk)", [0, 1], format_func=lambda x: "No (0)" if x == 0 else "Sí (1)")
        Sex = st.selectbox("Sexo (Sex: 0=Mujer, 1=Hombre)", [0, 1], format_func=lambda x: "Mujer (0)" if x == 0 else "Hombre (1)")
        Age = st.slider("Categoría etaria (Age: 1=18-24 ... 13=80+)", min_value=1, max_value=13, value=8)
        Education = st.slider("Nivel educacional (Education: 1 a 6)", min_value=1, max_value=6, value=5)
        Income = st.slider("Tramo de ingresos (Income: 1 a 8)", min_value=1, max_value=8, value=6)

    submitted = st.form_submit_button("Calcular predicción")

if submitted:
    input_df = pd.DataFrame([{
        "HighBP": HighBP,
        "HighChol": HighChol,
        "CholCheck": CholCheck,
        "BMI": BMI,
        "Smoker": Smoker,
        "Stroke": Stroke,
        "HeartDiseaseorAttack": HeartDiseaseorAttack,
        "PhysActivity": PhysActivity,
        "Fruits": Fruits,
        "Veggies": Veggies,
        "HvyAlcoholConsump": HvyAlcoholConsump,
        "AnyHealthcare": AnyHealthcare,
        "NoDocbcCost": NoDocbcCost,
        "GenHlth": GenHlth,
        "MentHlth": MentHlth,
        "PhysHlth": PhysHlth,
        "DiffWalk": DiffWalk,
        "Sex": Sex,
        "Age": Age,
        "Education": Education,
        "Income": Income
    }])[artifact["feature_names"]]

    cleaned_input = clean_features(input_df)
    prob_clase_1 = float(model.predict_proba(cleaned_input)[0, 1])
    pred_clase = int(prob_clase_1 >= threshold)

    st.divider()
    r1, r2 = st.columns(2)
    r1.metric(
        "Clase predicha",
        "1 — Invitar a examen (Prediabetes/Diabetes)" if pred_clase == 1 else "0 — Sin riesgo prioritario"
    )
    r2.metric("Probabilidad estimada (Clase 1)", f"{prob_clase_1 * 100:.2f}%")
