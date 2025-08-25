import streamlit as st
from chatbot import Chatbot

st.title("❤️ Love Master")
st.caption("Parlez moi d'amour et je vous apprendrais l'amour.")

# Initialiser le chatbot
try:
    if 'chatbot' not in st.session_state:
        st.session_state.chatbot = Chatbot()
except ValueError as e:
    st.error(f"Erreur d'initialisation : {e}")
    st.stop()

# Initialiser l'historique du chat
if 'messages' not in st.session_state:
    st.session_state.messages = []

# Afficher les messages de l'historique
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Accepter l'entrée de l'utilisateur
if prompt := st.chat_input("Dites-moi tout..."):
    # Ajouter le message de l'utilisateur à l'historique
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Obtenir et afficher la réponse du bot
    with st.chat_message("assistant"):
        with st.spinner("Je réfléchis..."):
            response = st.session_state.chatbot.ask(prompt)
            st.markdown(response)
    
    # Ajouter la réponse du bot à l'historique
    st.session_state.messages.append({"role": "assistant", "content": response})
