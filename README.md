# Proyecto Capstone: Predicción de Precios de Autos Usados con IA

Este es mi proyecto final donde aplico conceptos de Machine Learning e Inteligencia Artificial Generativa. El objetivo es resolver el problema de estimar correctamente el precio de un auto de segunda mano usando sus datos históricos y complementar esta predicción mediante modelos de lenguaje (Multimodal LLM) que evalúan una fotografía del vehículo.

## Tecnologías Implementadas

- **Python**: Lenguaje principal.
- **Pandas y OpenPyXL**: Para procesar, explorar y limpiar el dataset (`Autos.xlsx`), removiendo valores nulos o atípicos y dejando los datos listos para el entrenamiento.
- **Scikit-Learn (ML)**: Utilicé un `RandomForestRegressor` ensamblado en un pipeline con un `OneHotEncoder`. Originalmente iba a usar regresión lineal pero los bosques aleatorios subieron el R² a más de 94%.
- **Streamlit**: Para construir la interfaz de usuario interactiva sin salir de Python.
- **Google Gemini (LLM / Computer Vision)**: Conecté el framework para analizar la foto, buscando penalizar automáticmante el precio final si se detectan golpes físicos en lugar de sólo fijarse en la edad del auto.

## Estructura del Aplicativo

- `data/Autos.xlsx`: El dataset con los registros base del mercado usado a analizar.
- `train.py`: Es el script secundario. Solamente corro esto una vez para procesar los datos matemáticamente y poder exportar mi modelo entrenado con la experiencia aprendida.
- `models/linear_regression_model.joblib`: Es el modelo compilado ya entrenado (lo llamé así por facilidad pero el algoritmo es Random Forest). 
- `app.py`: El script principal del proyecto. Levanta la página web, pide interactuar, carga el cerebro guardado y hace el ping a la API de LLMs.
- `requirements.txt`: Archivo para restaurar dependencias del proyecto rápidamente.
- `.streamlit/secrets.toml`: (Directorio excluido por Git) Es la zona segura donde tengo mi clave para la API.

## Cómo ejecutar mi proyecto localmente

1. **Clonar el repositorio y entrar a la carpeta del proyecto:**
   ```bash
   git clone https://github.com/TU_USUARIO/TU_REPOSITORIO.git
   cd TU_REPOSITORIO
   ```

2. **Crear e inicializar un entorno virtual (muy recomendado para no cruzar dependencias):**
   ```bash
   python -m venv venv
   
   # Para activar el entorno en Windows:
   venv\Scripts\activate
   # Para activar el entorno en Mac/Linux:
   source venv/bin/activate
   ```

3. **Instalar todas las dependencias de ciencia de datos y web:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configurar de forma segura la clave del LLM:**
   Tienes que crear una carpeta oculta `.streamlit/` y adentro un archivo llamado `secrets.toml` con tu propia llave:
   ```toml
   # La ruta debe ser: .streamlit/secrets.toml
   GEMINI_API_KEY = "MI_CLAVE_DE_GOOGLE_AQUI"
   ```

5. **(Opcional) Re-entrenar el modelo predictivo RandomForest:**
   Si modificaste o añadiste modelos de autos al Excel `Autos.xlsx` y quieres que el modelo aprenda, corre:
   ```bash
   python train.py
   ```

6. **Ejecutar y abrir la interfaz del proyecto en el navegador:**
   ```bash
   streamlit run app.py
   ```
