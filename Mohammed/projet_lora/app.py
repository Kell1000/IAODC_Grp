
import streamlit as st
import requests
import json

API_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="Assistant Support Informatique",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Assistant de Support Informatique")
st.caption("Comparaison du modèle de base et du modèle adapté avec LoRA")

st.info(
    "Saisissez un ticket informatique pour comparer "
    "les réponses des deux modèles."
)

message = st.text_area(
    "Décrivez votre problème informatique :",
    placeholder="Exemple : Je n'arrive plus à accéder à mon compte.",
    height=120
)

if st.button("Analyser le ticket", type="primary"):

    if not message.strip():
        st.warning("Veuillez saisir un ticket.")
    else:
        try:
            with st.spinner("Analyse par les deux modèles..."):

                base_response = requests.post(
                    f"{API_URL}/predict_base",
                    json={"message": message},
                    timeout=300
                )

                lora_response = requests.post(
                    f"{API_URL}/predict",
                    json={"message": message},
                    timeout=300
                )

                base_response.raise_for_status()
                lora_response.raise_for_status()

                base_result = base_response.json()
                lora_result = lora_response.json()

            col1, col2 = st.columns(2)

            with col1:
                st.subheader("🔵 Modèle de base")
                if base_result.get("success"):
                    st.json(base_result["result"])
                else:
                    st.warning(base_result.get("raw_response"))

            with col2:
                st.subheader("🟢 Modèle LoRA")
                if lora_result.get("success"):
                    st.json(lora_result["result"])
                else:
                    st.warning(lora_result.get("raw_response"))

        except requests.RequestException as error:
            st.error(f"Erreur de connexion à l'API : {error}")

st.divider()
st.caption("Projet Fine-Tuning léger avec LoRA | Démonstration locale")
