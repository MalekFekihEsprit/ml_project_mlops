import streamlit as st
import requests

st.set_page_config(page_title="Prédiction Churn", page_icon="🏦")
st.title("🏦 Prédiction du Churn Client")
st.write("Remplissez les informations du client pour prédire s'il va quitter la banque.")

# Création du formulaire
with st.form("prediction_form"):
    col1, col2 = st.columns(2)
    with col1:
        credit_score = st.number_input("Credit Score", min_value=300, max_value=900, value=600)
        age = st.number_input("Âge", min_value=18, max_value=100, value=40)
        balance = st.number_input("Solde (Balance)", min_value=0.0, value=50000.0)
        salary = st.number_input("Salaire Estimé", min_value=0.0, value=50000.0)
    with col2:
        gender = st.selectbox("Genre", options=["Femme (0)", "Homme (1)"])
        tenure = st.slider("Ancienneté (années)", 0, 10, 3)
        num_products = st.selectbox("Nombre de produits", [1, 2, 3, 4])
        is_active = st.selectbox("Membre actif", options=["Oui (1)", "Non (0)"])
        has_cr_card = st.selectbox("Possède une carte de crédit", options=["Oui (1)", "Non (0)"])

    submit = st.form_submit_button("Prédire")

if submit:
    # Préparation des données pour l'API
    payload = {
        "CreditScore": credit_score,
        "Gender": 0 if "Femme" in gender else 1,
        "Age": age,
        "Tenure": tenure,
        "Balance": balance,
        "NumOfProducts": num_products,
        "HasCrCard": 1 if "Oui" in has_cr_card else 0,
        "IsActiveMember": 1 if "Oui" in is_active else 0,
        "EstimatedSalary": salary
    }
    
    try:
        # Appel à l'API FastAPI (qui tourne sur le port 8000)
        response = requests.post("http://localhost:8000/predict", json=payload)
        
        if response.status_code == 200:
            result = response.json()
            prediction = result["prediction"]
            interpretation = result["interpretation"]
            
            if prediction == 1:
                st.error(f"⚠️ **Résultat :** {interpretation} (Risque élevé)")
            else:
                st.success(f"✅ **Résultat :** {interpretation} (Risque faible)")
        else:
            st.warning(f"Erreur de l'API : {response.status_code}")
    except Exception as e:
        st.error(f"Impossible de contacter l'API. Assurez-vous qu'elle est lancée. Erreur : {e}")
