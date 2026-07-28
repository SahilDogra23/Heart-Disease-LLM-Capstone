# Streamlit chat interface for the heart disease risk assistant.

import sys
import os
# make sure the repo root is importable when Streamlit runs this file
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st
from src.interface import analyze
from src.responder import generate_response

st.set_page_config(page_title="Heart Disease Risk Assistant", page_icon="H")
st.title("Heart Disease Risk Assistant")
st.caption("Describe your health details in plain English. This is not medical advice.")

# seed the conversation once
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Hi! Tell me about your health details, for example: "
                "\"I'm a 55-year-old man with chest pain, blood pressure 130, "
                "cholesterol 240, and max heart rate 150.\""
            ),
        }
    ]

# redraw the whole history each run
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# handle a new user message
user_text = st.chat_input("Describe your health details...")
if user_text:
    st.session_state.messages.append({"role": "user", "content": user_text})
    with st.chat_message("user"):
        st.markdown(user_text)

    with st.chat_message("assistant"):
        with st.spinner("Analyzing..."):
            result = analyze(user_text)
            reply = generate_response(result)
        st.markdown(reply)

    st.session_state.messages.append({"role": "assistant", "content": reply})