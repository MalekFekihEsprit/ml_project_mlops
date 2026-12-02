from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import joblib
import os

# Initialisation de l'application FastAPI
app = FastAPI(title="Churn Prediction API", description="API pour prédire si un client va quitter la banque")

# Chemin vers le modèle sauvegardé
MODEL_PATH = "random_forest_model.joblib"

# Chargement du modèle au démarrage de l'API
if not os.path.exists(MODEL_PATH):
    raise RuntimeError(f"Le modèle {MODEL_PATH} est introuvable. Veuillez l'entraîner d'abord.")
model = joblib.load(MODEL_PATH)

# Définition du schéma de données attendues (basé sur les colonnes de ton entraînement)
class CustomerData(BaseModel):
    CreditScore: int
    Gender: int
    Age: int
    Tenure: int
    Balance: float
    NumOfProducts: int
    HasCrCard: int
    IsActiveMember: int
    EstimatedSalary: float

@app.get("/")
def read_root():
    return {"message": "Bienvenue sur l'API de prédiction de Churn. Allez sur /docs pour tester."}

@app.post("/predict")
def predict(data: CustomerData):
    try:
        # Conversion des données JSON en DataFrame Pandas (ce que le modèle attend)
        input_df = pd.DataFrame([data.model_dump()])
        
        # S'assurer que l'ordre des colonnes correspond à l'entraînement
        expected_columns = ['CreditScore', 'Gender', 'Age', 'Tenure', 'Balance', 
                            'NumOfProducts', 'HasCrCard', 'IsActiveMember', 'EstimatedSalary']
        input_df = input_df[expected_columns]
        
        # Prédiction
        prediction = model.predict(input_df)[0]
        
        # Renvoi du résultat
        return {"prediction": int(prediction), "interpretation": "Client va quitter" if prediction == 1 else "Client va rester"}
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur lors de la prédiction : {str(e)}")
