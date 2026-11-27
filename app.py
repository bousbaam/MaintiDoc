from pathlib import Path
from tempfile import TemporaryDirectory

import streamlit as st

from maintidoc.citations import render_reference
from maintidoc.service import MaintiDocService


@st.cache_resource
def get_service() -> MaintiDocService:
    return MaintiDocService()


st.set_page_config(page_title="MaintiDoc", page_icon="🛠️", layout="wide")
st.title("MaintiDoc")
st.caption("Assistant documentaire multimodal — réponses fondées sur des sources vérifiables")

with st.sidebar:
    st.header("Corpus")
    uploaded = st.file_uploader("Charger un PDF", type=["pdf"])
    if uploaded and st.button("Indexer le document", type="primary"):
        try:
            with TemporaryDirectory() as directory:
                temporary_path = Path(directory) / Path(uploaded.name).name
                temporary_path.write_bytes(uploaded.getbuffer())
                with st.spinner("Extraction du texte, des tableaux et des images..."):
                    count = get_service().ingest(temporary_path)
            st.success(f"{count} elements indexes.")
        except Exception as exc:
            st.error(f"Indexation impossible : {exc}")

question = st.text_area("Question technique", placeholder="Que montre la figure de la page 3 ?")
if st.button("Rechercher et repondre", disabled=not question):
    try:
        with st.spinner("Recherche des preuves et generation de la reponse..."):
            result = get_service().ask(question)
        st.subheader("Reponse")
        st.write(result.answer)
        if result.uncertainties:
            st.warning("\n".join(result.uncertainties))
        if result.clarification_question:
            st.info(result.clarification_question)
        st.subheader("Sources recuperees")
        for citation in result.citations:
            with st.expander(render_reference(citation)):
                st.write(citation.excerpt)
    except Exception as exc:
        st.error(f"Question impossible : {exc}")

st.divider()
st.caption(
    "Aide documentaire uniquement. MaintiDoc ne pilote aucun equipement, ne garantit pas un "
    "diagnostic et ne remplace pas un technicien habilite."
)

