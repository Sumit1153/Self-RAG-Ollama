"""Web app: streamlit run app.py"""
import streamlit as st

from self_rag import answer_question, build_app

st.title("Self-RAG")


@st.cache_resource
def load():
    return build_app()


question = st.text_input("Question", placeholder="Who is the CEO of Use Pen Ltd.?")
if st.button("Ask") and question.strip():
    try:
        with st.spinner("Working..."):
            result = answer_question(load(), question.strip())
    except Exception as e:
        st.error(f"The run stopped: {e}. Check that Ollama is running and the models are pulled.")
    else:
        st.write(result["answer"])
        with st.expander("Steps taken"):
            st.write(result["trace"])
