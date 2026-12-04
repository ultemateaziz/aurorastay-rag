import os

import requests
import streamlit as st

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:7860")

st.set_page_config(page_title="AuroraStay Staff Assistant", page_icon="🏨")
st.title("AuroraStay Hotels — Staff Q&A Assistant")
st.caption("Ask policy questions grounded in AuroraStay documents.")

question = st.text_input("Enter your question:", placeholder="e.g., What is the pet fee?")

if st.button("Ask", type="primary") and question.strip():
    with st.spinner("Searching policy documents..."):
        try:
            resp = requests.post(
                f"{BACKEND_URL}/ask",
                json={"question": question.strip()},
                timeout=60,
            )
            resp.raise_for_status()
            data = resp.json()
            st.subheader("Answer")
            st.write(data.get("answer", ""))

            st.subheader("Supporting Sources")
            for i, src in enumerate(data.get("sources", []), 1):
                with st.expander(f"Source {i}: {src.get('source', 'unknown')}"):
                    st.write(src.get("content", ""))
        except requests.RequestException as exc:
            st.error(f"Backend error: {exc}")
