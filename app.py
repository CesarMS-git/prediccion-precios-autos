import streamlit as st
import pandas as pd
import joblib
import google.generativeai as genai
from PIL import Image

# configuracion general de la pagina web
st.set_page_config(page_title="Predicción de Autos", layout="wide")

st.title("Predicción Inteligente de Valoración de Autos")
st.write("Esta aplicación estima el valor de mercado base de su automóvil y utiliza Inteligencia Artificial para ajustar el precio según el estado físico detectado en la fotografía adjunta.")

# intento cargar mi api key desde el archivo oculto
try:
    api_key = st.secrets["GEMINI_API_KEY"]
except:
    api_key = None

# usamos cache para no cargar el modelo pesado en cada click
@st.cache_resource
def load_model():
    return joblib.load('models/linear_regression_model.joblib')

# leemos los datos originales puros para llenar los selectores
@st.cache_data
def load_data():
    try:
        df_cars = pd.read_excel('data/Autos.xlsx')
        df_cars = df_cars.dropna(subset=['make', 'MODELS', 'year', 'odometer', 'price'])
        # estandarizar los textos para agrupar las marcas bien
        df_cars['make'] = df_cars['make'].astype(str).str.title()
        df_cars['MODELS'] = df_cars['MODELS'].astype(str).str.title()
        return df_cars
    except Exception as e:
        return pd.DataFrame({'make': ["Toyota"], 'MODELS': ["Corolla"], 'year': [2015], 'odometer': [50000], 'price': [15000]})

df_cars = load_data()

try:
    model = load_model()
except Exception as e:
    st.error("Atención: Ejecute `python train.py` en su terminal para entrenar el modelo antes de ejecutar.")
    st.stop()
    
# funcion para consumir la api de vision y sacar el diagnostico
def analyze_image_with_gemini(image_file, api_key):
    genai.configure(api_key=api_key)
    img = Image.open(image_file)
    
    # busco cual modelo de gemini sirve para analizar imagenes y evito errores 404
    available_models = [m.name for m in genai.list_models() if 'generateContent' in m.supported_generation_methods]
    model_name = 'gemini-2.5-flash' 
    
    for m in ['models/gemini-2.5-flash', 'models/gemini-2.0-flash', 'models/gemini-flash-latest', 'models/gemini-1.5-flash']:
        if m in available_models:
            model_name = m
            break
            
    model = genai.GenerativeModel(model_name)
    
    # darle las instrucciones al LLM
    prompt = """
    Actúa como un experto tasador de autos usados.
    Analiza la imagen de este vehículo y evalúa su estado exterior (pintura, abolladuras, integridad, etc.).
    Responde estrictamente con un reporte muy breve (de máximo 2 oraciones) describiendo todos los daños visibles o elogiando su buen aspecto.
    En la última línea, escribe SOLAMENTE un número decimal entre 0.70 y 1.05. Este número representa el factor de depreciación por el estado visual (1.0 = normal, menores a 1.0 = daños penalizan precio, >1.0 = impecable/como nuevo).
    """
    
    response = model.generate_content([prompt, img])
    lines = [line.strip() for line in response.text.strip().split('\n') if line.strip()]
    
    # extraer el texto y el descuento final de la salida
    if len(lines) >= 2:
        status_desc = " ".join(lines[:-1])
        try:
            discount = float(lines[-1].strip())
        except:
            discount = 0.95
    else:
        status_desc = lines[0] if lines else "Auto verificado."
        discount = 0.95
        
    # limites definidos para no arruinar el precio base (no bajar mas del 30%)
    discount = max(0.70, min(1.05, discount))
        
    return {
        "status_description": status_desc,
        "discount_factor": discount
    }

st.markdown("### 1. Ingresar Datos de la Unidad")
col1, col2, col3, col4 = st.columns(4)

with col1:
    makes_list = sorted(df_cars['make'].unique().tolist())
    make = st.selectbox("Marca", makes_list)
with col2:
    # menu dinamico que se filtra cuando escoges la marca
    models_list = sorted(df_cars[df_cars['make'] == make]['MODELS'].unique().tolist())
    car_model = st.selectbox("Modelo Exacto", models_list)
with col3:
    year = st.number_input("Año", min_value=1990, max_value=2024, value=2015, step=1)
with col4:
    odometer = st.number_input("Odómetro", min_value=0, max_value=500000, value=50000, step=1000)

st.markdown("### 2. Cargar Fotografía")
uploaded_file = st.file_uploader("", type=["jpg", "jpeg", "png"])

if st.button("Predecir Precio Estimado", type="primary"):
    with st.spinner("Calculando métricas base con algoritmos de Machine Learning..."):
        # preparamos el framework para lo que pregunto el usuario en la UI
        input_data = pd.DataFrame({
            'make': [make.strip().title()],
            'MODELS': [car_model.strip().title()],
            'year': [year], 
            'odometer': [odometer]
        })
        
        # convertir a pesos los dolares que da originalmente la base
        TASA_MXN = 20.50
        
        try:
            base_price_usd = model.predict(input_data)[0]
            base_price_usd = max(base_price_usd, 300) 
            base_price = base_price_usd * TASA_MXN
        except Exception as e:
            base_price = 5000 * TASA_MXN 
            st.warning("La marca seleccionada carece de representación completa. Utilizando promedio.")
            
    st.markdown("---")
    
    # si traen foto llamamos al LLM visual
    if uploaded_file is not None:
        c1, c2 = st.columns([1, 2])
        with c1:
            st.image(uploaded_file, caption="Evaluación Visual en Progreso", use_container_width=True)
            
        with c2:
            if not api_key or api_key == "TU_API_KEY_AQUI":
                st.error("Falta de configuración: No se detectó la clave de acceso a Gemini.")
                st.info(f"Precio Matemático Recomendado: **${base_price:,.2f} MXN**")
            else:
                with st.spinner("Procesando y evaluando imagen con Inteligencia Artificial Multimodal..."):
                    try:
                        vision_result = analyze_image_with_gemini(uploaded_file, api_key)
                        final_price = base_price * vision_result['discount_factor']
                        descuento_porcentaje = (vision_result['discount_factor'] - 1) * 100

                        st.success("Análisis Visual Completado")
                        st.markdown("#### Reporte Estético")
                        st.info(f"*{vision_result['status_description']}*")
                        
                        st.markdown(f"#### Valoración Técnica")
                        st.metric("Precio Matemático Base", f"${base_price:,.2f} MXN")
                        
                        label_delta = f"{descuento_porcentaje:.1f}% ajuste estético"
                        st.metric("Precio Final Estimado", f"${final_price:,.2f} MXN", delta=label_delta, delta_color="normal")
                    except Exception as e:
                        st.error(f"Error crítico en la conexión de IA: {e}")
                        
    else:
        st.success("Predicción Numérica Completada.")
        st.metric("Precio Base Sugerido", f"${base_price:,.2f} MXN")
        st.info("Cargue una imagen y asegure la validación de su clave API para habilitar la valoración visual.")
