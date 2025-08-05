# app.py
import streamlit as st
from rag_pipeline import rag_answer

st.set_page_config(page_title="Chatbot personnel avec Qwen", page_icon="🤖")

st.title("🤖 Chatbot personnel RAG avec Qwen3")
st.markdown("Pose une question à ton chatbot personnalisé !")

# Choix du LLM
llm_choice = st.selectbox("Choisir le LLM :", ["local", "claude"], format_func=lambda x: "Qwen3 (local)" if x=="local" else "Claude (API)")

# Zone de saisie utilisateur
user_question = st.text_input("💬 Ta question :")

# Répondre
if st.button(f"Obtenir une réponse avec {'Qwen3 (local)' if llm_choice=='local' else 'Claude (API)'}") and user_question:
    with st.spinner(f"{'Qwen réfléchit...' if llm_choice=='local' else 'Claude réfléchit...'} 🧠"):
        try:
            answer = rag_answer(user_question, llm=llm_choice)
            st.success("✅ Réponse générée :")
            st.write(answer)
        except Exception as e:
            st.error(f"❌ Une erreur est survenue : {e}")
