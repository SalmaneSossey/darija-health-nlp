from __future__ import annotations

import os

import requests
import streamlit as st


API_URL = os.getenv("API_URL", "http://localhost:8000/predict")
GUIDANCE_API_URL = os.getenv(
    "GUIDANCE_API_URL", f"{API_URL.rstrip('/').rsplit('/', 1)[0]}/guidance"
)
EXAMPLES = [
    "3ndi sda3 w dwakha",
    "عندي ألم فالصدر وضيق فالتنفس",
    "j’ai mal au ventre depuis 3 jours",
    "waldi 3ndo skhana w k7a",
]


st.set_page_config(page_title="Darija Health NLP", page_icon="DH", layout="centered")
st.title("Darija Health NLP")
guidance_tab, triage_tab = st.tabs(["Public health guidance", "Triage demo"])

with guidance_tab:
    st.write("Ask about Moroccan public health services in Darija, Arabic, or French.")
    with st.form("guidance"):
        question = st.text_input(
            "Question", value="kifach nakhod rdv f sbitar 3omomi?", max_chars=500
        )
        mode = st.radio(
            "Answer mode", ["Cloud answer", "Source passage"], horizontal=True
        )
        st.caption("Use example questions without personal details. Cloud mode sends the question and relevant public passages to a hosted model.")
        submitted = st.form_submit_button("Ask", type="primary")

    if submitted:
        if not question.strip():
            st.warning("Enter a question to continue.")
        else:
            try:
                with st.spinner("Checking public health sources…"):
                    response = requests.post(
                        GUIDANCE_API_URL,
                        json={
                            "question": question,
                            "mode": "generative" if mode == "Cloud answer" else "extractive",
                        },
                        timeout=70,
                    )
                response.raise_for_status()
                guidance = response.json()
            except requests.HTTPError as exc:
                if exc.response.status_code == 503:
                    st.warning("The cloud answer is unavailable. Select Source passage to view the best match.")
                else:
                    st.error("The guidance request failed. Try again.")
            except requests.RequestException:
                st.error("Could not reach the guidance API. Try again.")
            else:
                if guidance["status"] == "answered":
                    st.subheader("Answer" if mode == "Cloud answer" else "Top source passage")
                    st.text(guidance["answer"])
                    for source in guidance["retrieved"]:
                        if source["id"] in guidance["source_ids"]:
                            st.link_button(source["title"], source["url"])
                else:
                    st.info(guidance["answer"])

                if guidance["retrieved"]:
                    with st.expander("Passages retrieved"):
                        for source in guidance["retrieved"]:
                            st.write(source["title"])
                            st.caption(f"Text similarity {source['similarity']:.2f}")
                            st.write(source["passage"])

with triage_tab:
    st.subheader("Moroccan Medical Triage Assistant")
    st.warning(
        "This tool is for academic and educational orientation only. It does not provide diagnosis and does not replace a doctor."
    )

    selected = st.selectbox("Example messages", [""] + EXAMPLES)
    default_message = selected or "3ndi wje3 f sedri w di9 f nefs"
    message = st.text_area("Patient message", value=default_message, height=130)

    if st.button("Analyze", type="primary"):
        try:
            response = requests.post(API_URL, json={"message": message}, timeout=15)
            response.raise_for_status()
            result = response.json()
        except requests.RequestException as exc:
            st.error(f"Could not reach the API: {exc}")
        else:
            st.markdown("### Results")
            col1, col2 = st.columns(2)
            col1.metric("Specialty", result["predicted_specialty"])
            col2.metric("Urgency", result["urgency"])
            st.write("Symptoms:", ", ".join(result["symptoms"]) if result["symptoms"] else "No canonical symptoms detected")
            st.info(result["recommendation"])
            st.caption(result["disclaimer"])
