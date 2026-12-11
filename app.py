from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Riesgo de diabetes / prediabetes", layout="wide")


@st.cache_resource
def cargar_modelo():
    return joblib.load(Path(__file__).parent / "modelo_diabetes_ganador.joblib")


try:
    art = cargar_modelo()
except Exception as e:
    st.error(f"No se pudo cargar el modelo. Revisa que el .joblib esté en el repositorio. Detalle: {e}")
    st.stop()

modelo, umbral, m = art["model"], art["threshold"], art["test_metrics"]

st.title("Clasificador de riesgo de diabetes / prediabetes")
st.caption(f"Modelo ganador: HistGradientBoosting, umbral {umbral:.3f}. Métrica principal: F1 de la clase 1. "
           "Fuente: CDC Diabetes Health Indicators (UCI). Es un tamizaje, no un diagnóstico.")

st.header("Desempeño en datos de prueba")
col = st.columns(2)
col[0].metric("Exactitud", f"{m['Exactitud']:.4f}")
col[1].metric("AUC-ROC", f"{m['AUC-ROC']:.4f}")
st.table(pd.DataFrame(
    {f"Clase {c}": [f"{m[f'{n} (C{c})']:.4f}" for n in ("Precisión", "Recall", "F1-Score")] for c in (0, 1)},
    index=["Precisión", "Recall", "F1"]))
st.subheader("Matriz de confusión (personas en el conjunto de prueba)")
st.table(pd.DataFrame(art["test_cm"], index=["Real 0 (sin diabetes)", "Real 1 (pre/diabetes)"],
                      columns=["Predicho 0", "Predicho 1"]))

SI_NO = {
    "HighBP": "¿Presión arterial alta?", "HighChol": "¿Colesterol alto?",
    "CholCheck": "¿Control de colesterol en los últimos 5 años?",
    "Smoker": "¿Ha fumado al menos 100 cigarrillos en su vida?",
    "Stroke": "¿Ha tenido un accidente cerebrovascular?",
    "HeartDiseaseorAttack": "¿Enfermedad coronaria o infarto?",
    "PhysActivity": "¿Actividad física en los últimos 30 días?",
    "Fruits": "¿Come fruta al menos 1 vez al día?", "Veggies": "¿Come verduras al menos 1 vez al día?",
    "HvyAlcoholConsump": "¿Consumo elevado de alcohol?", "AnyHealthcare": "¿Tiene cobertura de salud?",
    "NoDocbcCost": "¿Dejó de ir al médico por costo?",
    "DiffWalk": "¿Dificultad seria para caminar o subir escaleras?",
}
EDADES = ["18-24", "25-29", "30-34", "35-39", "40-44", "45-49", "50-54", "55-59", "60-64",
          "65-69", "70-74", "75-79", "80 o más"]
EDUCACION = ["Sin escolaridad / kínder", "Cursos 1 a 8", "Cursos 9 a 11", "Media completa",
             "Superior incompleta", "Superior completa"]
INGRESOS = ["< 10.000", "10.000-15.000", "15.000-20.000", "20.000-25.000", "25.000-35.000",
            "35.000-50.000", "50.000-75.000", "75.000 o más"]


def categoria(etiqueta, opciones):
    return st.selectbox(etiqueta, range(1, len(opciones) + 1), index=None,
                        format_func=lambda x: opciones[x - 1], placeholder="Seleccione")


st.header("Evaluar a una persona")
d = {}
with st.form("persona"):
    cols = st.columns(3)
    for i, (var, pregunta) in enumerate(SI_NO.items()):
        with cols[i % 3]:
            d[var] = st.selectbox(pregunta, [0, 1], index=None, placeholder="Seleccione",
                                  format_func=lambda x: "Sí" if x else "No")
    a, b, c = st.columns(3)
    with a:
        d["BMI"] = st.number_input("Índice de masa corporal (12 a 98)", 12.0, 98.0, value=None, step=1.0)
        d["Sex"] = st.selectbox("Sexo", [0, 1], index=None, placeholder="Seleccione",
                                format_func=lambda x: "Hombre" if x else "Mujer")
        d["Age"] = categoria("Edad", EDADES)
    with b:
        d["GenHlth"] = categoria("Salud general", ["Excelente", "Muy buena", "Buena", "Regular", "Mala"])
        d["Education"] = categoria("Educación", EDUCACION)
        d["Income"] = categoria("Ingreso anual del hogar (USD)", INGRESOS)
    with c:
        d["MentHlth"] = st.number_input("Días de mala salud mental (0 a 30)", 0, 30, value=None)
        d["PhysHlth"] = st.number_input("Días de mala salud física (0 a 30)", 0, 30, value=None)
    enviar = st.form_submit_button("Calcular predicción")

if enviar:
    faltan = [SI_NO.get(k, k) for k, v in d.items() if v is None]
    if faltan:
        st.error("Completa estos campos y vuelve a calcular: " + ", ".join(faltan))
    else:
        try:
            fila = pd.DataFrame([d])[art["feature_names"]].astype(float)
            fila["BMI"] = fila["BMI"].clip(12, 70)  # misma limpieza del cuaderno
            p = float(modelo.predict_proba(fila)[0, 1])
            if p >= umbral:
                st.warning("Clase 1: invitar a examen de confirmación.")
            else:
                st.success("Clase 0: sin prioridad de examen según el modelo.")
            st.metric("Probabilidad estimada de clase 1", f"{p:.1%}")
            st.caption(f"Se clasifica como 1 desde {umbral:.1%}. El modelo usa pesos balanceados, "
                       "por lo que este puntaje no equivale a la prevalencia real.")
        except Exception as e:
            st.error(f"No se pudo calcular. Revisa los datos ingresados. Detalle: {e}")
