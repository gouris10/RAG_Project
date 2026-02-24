import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"  # <--- FORCE LEGACY MODE

import streamlit as st
from rag_engine import load_system
from translator import translate_to_english, translate_to_hindi

st.set_page_config(page_title="NCERT AI Tutor", layout="wide")

st.title("NCERT AI Tutor (Local Mistral)")

# Initialize session state for the RAG engine (so we don't reload model every click)
if "qa_chain" not in st.session_state:
    with st.spinner("Loading Mistral 7B & Vector Database..."):
        st.session_state.qa_chain = load_system()
    st.success("System Ready!")

# Sidebar for options
language = st.sidebar.selectbox("Select Language / भाषा चुनें", ["English", "Hindi"])

# Chat Interface
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

prompt = st.chat_input("Ask a question about the textbook...")

if prompt:
    # 1. Display User Message
    st.chat_message("user").markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    # 2. Process Query
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            
            # Translate if Hindi
            processing_prompt = prompt
            if language == "Hindi":
                processing_prompt = translate_to_english(prompt)

            # Get Answer from RAG
            response = st.session_state.qa_chain.invoke(processing_prompt)
            answer_text = response['result']
            sources = [doc.metadata['source'] for doc in response['source_documents']]

            # Translate back if needed
            if language == "Hindi":
                answer_text = translate_to_hindi(answer_text)

            # Display
            st.markdown(answer_text)
            st.caption(f"Sources: {', '.join(set(sources))}")
            
            # Save history
            st.session_state.messages.append({"role": "assistant", "content": answer_text})