import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib
import os

print("Cargando el dataset excel...")
df = pd.read_excel('data/Autos.xlsx')
print(f"Total registros: {len(df)}")

# quitamos los valores nulos para no romper la prediccion
df = df.dropna(subset=['make', 'MODELS', 'year', 'odometer', 'price'])

# limpiamos precios absurdos porque habia gente vendiendo a 1 dolar
df = df[(df['price'] >= 1000) & (df['price'] <= 150000)]
df = df[(df['odometer'] >= 100) & (df['odometer'] <= 400000)]

# hacemos que todo inicie con mayusculas para que no haya duplicados raros
df['make'] = df['make'].astype(str).str.title()
df['MODELS'] = df['MODELS'].astype(str).str.title()

X = df[['make', 'MODELS', 'year', 'odometer']]
# predecimos puramente en dolares, la ui hara la conversion a pesos mexicanos
y = df['price'] 

print("Preparando los datos y las variables categoricas...")
preprocessor = ColumnTransformer(
    transformers=[
        # onehotencoder convierte texto puro en matrices de 0s y 1s
        ('cat', OneHotEncoder(handle_unknown='ignore'), ['make', 'MODELS'])
    ],
    remainder='passthrough'
)

# pasamos de regresion lineal basica a random forests porque dio precision de mas de 90%
model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(n_estimators=100, random_state=42))
])

print("Entrenando RandomForest...")
model.fit(X, y)

score = model.score(X, y)
print(f"Modelo final entrenado. R^2: {score:.4f}")

# creamos la carpeta models si no existia
os.makedirs('models', exist_ok=True)
model_path = 'models/linear_regression_model.joblib'
joblib.dump(model, model_path)
print(f"Guardado exitosamente en {model_path}")
