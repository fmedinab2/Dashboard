# Dashboard---1
Dashboard con los datos de CDC Diabetes Health Indicators (URL: https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators)

## Pasos para publicar en Render sin credenciales
#### 1. Ejecuta el cuaderno de Google Colab completo en Python para generar modelo_diabetes_ganador.joblib.

#### 2. Crear un repositorio en GitHub y subir app.py, requirements.txt y modelo_diabetes_ganador.joblib.

#### 3. Ingresa a Render, crea un New + → Web Service, conecta tu repositorio y configura: 
- Build Command: pip install -r requirements.txt 
- Start Command: streamlit run app.py --server.port $PORT --server.address 0.0.0.0
- . En Environment agrega PYTHON_VERSION = 3.12.8 

##### Espera a que termine el despliegue, comprueba que la URL cargue sin pedir usuario ni contraseña y pega esa URL pública al inicio de tu informe PDF antes de subir el .ipynb y el .pdf a la plataforma del curso


## Estructura de archivos en repositorio GitHub
- app.py (interfaz web, métricas y matriz de confusión del modelo ganador, y formulario de predicción)
- modelo_diabetes_ganador.joblib (generado al ejecutar tu cuaderno)
- requirements.txt
