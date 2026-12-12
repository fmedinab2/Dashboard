from pathlib import Path

import altair as alt  # ya viene instalado con Streamlit: no es necesario agregarlo a requirements.txt
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Riesgo de diabetes / prediabetes", page_icon="🩺", layout="wide")

AZUL, NARANJA, TEXTO = "#1F4E9C", "#C2571A", "#1B2A41"


@st.cache_resource
def cargar_modelo():
    return joblib.load(Path(__file__).parent / "modelo_diabetes_ganador.joblib")


try:
    art = cargar_modelo()
except Exception as e:
    st.error(f"No se pudo cargar el modelo. Revisa que el .joblib esté en el repositorio. Detalle: {e}")
    st.stop()

modelo, umbral, m = art["model"], art["threshold"], art["test_metrics"]
cm = [[int(v) for v in fila] for fila in art["test_cm"]]
(vn, fp), (fn, vp) = cm


# ---------- Utilidades de formato (estilo chileno: miles con punto, decimales con coma) ----------
def miles(n):
    return f"{int(n):,}".replace(",", ".")


def pct(x, dec=1):
    return f"{x * 100:.{dec}f}".replace(".", ",") + " %"


def dec(x, d=4):
    return f"{x:.{d}f}".replace(".", ",")


# ---------- Matriz de confusión ----------
def grafico_matriz(cm):
    """Heatmap con conteo, tipo de celda y % de la fila real. Aciertos en azul, errores en naranja."""
    ETQ_REAL = ["Real: sin diabetes (0)", "Real: pre/diabetes (1)"]
    ETQ_PRED = ["Predicho: sin riesgo (0)", "Predicho: riesgo (1)"]
    celdas = [
        (ETQ_REAL[0], ETQ_PRED[0], cm[0][0], "Verdadero negativo", 0, True),
        (ETQ_REAL[0], ETQ_PRED[1], cm[0][1], "Falso positivo", 0, False),
        (ETQ_REAL[1], ETQ_PRED[0], cm[1][0], "Falso negativo", 1, False),
        (ETQ_REAL[1], ETQ_PRED[1], cm[1][1], "Verdadero positivo", 1, True),
    ]
    total_fila = [sum(cm[0]), sum(cm[1])]
    df = pd.DataFrame(celdas, columns=["real", "pred", "n", "tipo", "fila", "acierto"])
    df["pct"] = df.apply(lambda r: r.n / total_fila[r.fila], axis=1)
    df["texto_n"] = df["n"].map(miles)
    df["texto_sub"] = df["tipo"] + " · " + df["pct"].map(pct)
    df["pct_texto"] = df["pct"].map(pct)

    base = alt.Chart(df).encode(
        x=alt.X("pred:N", sort=ETQ_PRED, title=None,
                axis=alt.Axis(orient="top", labelAngle=0, labelFontSize=13, labelLimit=260,
                              ticks=False, domain=False, labelPadding=8)),
        y=alt.Y("real:N", sort=ETQ_REAL, title=None,
                axis=alt.Axis(labelFontSize=13, labelLimit=260, ticks=False, domain=False,
                              labelPadding=8)),
    )
    tooltip = [alt.Tooltip("tipo:N", title="Celda"), alt.Tooltip("texto_n:N", title="Personas"),
               alt.Tooltip("pct_texto:N", title="% de la fila real")]

    def capa(filtro, color_fin):
        return (base.transform_filter(filtro)
                .mark_rect(cornerRadius=10, stroke="white", strokeWidth=5)
                .encode(color=alt.Color("pct:Q", legend=None,
                                        scale=alt.Scale(domain=[0, 1], range=["#EEF4FB" if color_fin == AZUL
                                                                               else "#FDF1E7", color_fin])),
                        tooltip=tooltip))

    color_texto = alt.condition("datum.pct > 0.5", alt.value("white"), alt.value(TEXTO))
    numero = base.mark_text(fontSize=30, fontWeight="bold", dy=-10).encode(text="texto_n:N", color=color_texto)
    detalle = base.mark_text(fontSize=13, dy=22).encode(text="texto_sub:N", color=color_texto)

    return ((capa("datum.acierto", AZUL) + capa("!datum.acierto", NARANJA) + numero + detalle)
            .resolve_scale(color="independent")  # cada capa conserva su propia escala de color
            .properties(height=340)
            .configure_view(strokeWidth=0))


# ---------- Encabezado ----------
st.title("🩺 Clasificador de riesgo de diabetes / prediabetes")
st.caption(f"Modelo ganador: HistGradientBoosting, umbral {umbral:.3f}. Métrica principal: F1 de la clase 1. "
           "Fuente: CDC Diabetes Health Indicators (UCI). Es un tamizaje, no un diagnóstico.")

# ---------- Desempeño ----------
st.header("Desempeño en datos de prueba")
k = st.columns(5)
k[0].metric("Exactitud", dec(m["Exactitud"]))
k[1].metric("AUC-ROC", dec(m["AUC-ROC"]))
k[2].metric("Precisión (clase 1)", dec(m["Precisión (C1)"]))
k[3].metric("Recall (clase 1)", dec(m["Recall (C1)"]))
k[4].metric("F1 (clase 1) ⭐", dec(m["F1-Score (C1)"]), help="Métrica principal del negocio")

izq, der = st.columns([3, 2], gap="large")
with izq:
    st.subheader("Matriz de confusión")
    st.caption("Conjunto de prueba. El color indica el % de cada fila real (azul = acierto, naranja = error).")
    st.altair_chart(grafico_matriz(cm), use_container_width=True)
with der:
    st.subheader("Métricas por clase")
    st.table(pd.DataFrame(
        {f"Clase {c}": [dec(m[f"{n} (C{c})"]) for n in ("Precisión", "Recall", "F1-Score")] for c in (0, 1)},
        index=["Precisión", "Recall", "F1"]))
    with st.container(border=True):
        st.markdown("**¿Cómo leerla?**")
        st.markdown(
            f"- En el conjunto de prueba (**{miles(vn + fp + fp + vp)}** registros): De **{miles(fn + vp)}** personas con pre/diabetes,"
            f" el modelo detecta **{miles(vp)}** ({pct(vp / (vp + fn))}) y deja pasar **{miles(fn)}**.\n"
            f"- En el conjunto de prueba (**{miles(vn + fp + fp + vp)}** registros): De **{miles(vn + fp)}** personas sin diabetes,"
            f" **{miles(fp)}** ({pct(fp / (vn + fp))}) serían citadas a examen sin necesitarlo.\n"
            f"- De cada 100 personas citadas, **{round(100 * vp / (vp + fp))}** tienen realmente la condición."
        )

# ---------- Formulario ----------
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
OTRAS = {"BMI": "Índice de masa corporal", "Sex": "Sexo", "Age": "Edad", "GenHlth": "Salud general",
         "Education": "Educación", "Income": "Ingreso anual del hogar",
         "MentHlth": "Días de mala salud mental", "PhysHlth": "Días de mala salud física"}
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
    enviar = st.form_submit_button("Calcular predicción", type="primary")

if enviar:
    faltan = [SI_NO.get(k_, OTRAS.get(k_, k_)) for k_, v in d.items() if v is None]
    if faltan:
        st.error("Completa estos campos y vuelve a calcular: " + ", ".join(faltan))
    else:
        try:
            fila = pd.DataFrame([d])[art["feature_names"]].astype(float)
            fila["BMI"] = fila["BMI"].clip(12, 70)  # misma limpieza del cuaderno
            p = float(modelo.predict_proba(fila)[0, 1])
            r1, r2 = st.columns([1, 2])
            with r1:
                if p >= umbral:
                    st.warning("**Clase 1:** invitar a examen de confirmación.")
                else:
                    st.success("**Clase 0:** sin prioridad de examen según el modelo.")
                st.metric("Probabilidad estimada de clase 1", pct(p))
            with r2:
                st.progress(min(max(p, 0.0), 1.0), text=f"Probabilidad {pct(p)} · umbral de decisión {pct(umbral)}")
                st.caption(f"Se clasifica como 1 desde {pct(umbral)}. El modelo usa pesos balanceados, "
                           "por lo que este puntaje no equivale a la prevalencia real.")
        except Exception as e:
            st.error(f"No se pudo calcular. Revisa los datos ingresados. Detalle: {e}")
