# Utiliser une image Python "slim" pour réduire la taille et la surface d'attaque
FROM python:3.10-slim

# Définir le répertoire de travail dans le conteneur
WORKDIR /app

# Copier uniquement le fichier de dépendances pour profiter du cache Docker
COPY requirements.txt .

# Installer les dépendances (en ignorant les caches pour réduire la taille)
RUN pip install --no-cache-dir -r requirements.txt

# Copier le reste du code de l'application et les artefacts nécessaires
COPY app.py .
COPY model_pipeline.py .
COPY main.py .
COPY pipeline_prefect.py .
COPY random_forest_model.joblib .

# Exposer le port sur lequel l'API va tourner
EXPOSE 8000

# Commande pour lancer l'application FastAPI
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
