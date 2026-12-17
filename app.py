"""Small web UI: streamlit run app.py"""
import streamlit as st

from ask import load_assistant

st.set_page_config(page_title="RAG Document Assistant", page_icon="📄")
st.title("RAG Document Assistant")
st.caption("Searches 1,204 Wikipedia passages, answers with a citation, "
           "and says so when it can't find a reliable answer.")


@st.cache_resource
def get_assistant():
    return load_assistant()


question = st.text_input("Ask a question", placeholder="When were the Normans in Normandy?")
if question:
    result = get_assistant().ask(question)
    st.markdown(f"### Answer\n{result['answer']}")
    st.progress(result["confidence"], text=f"Confidence {result['confidence']:.2f}")
    with st.expander("Passages retrieved"):
        for pid, title in result["sources"]:
            st.write(f"- {title} ({pid})")
