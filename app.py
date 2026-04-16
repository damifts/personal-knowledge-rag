import os
import warnings

from dotenv import load_dotenv
from docx import Document
from pypdf import PdfReader
import streamlit as st

from utils import Embedder, chunk_text, clean_text, get_rfc3339_timestamp
from rag import RAGPipeline
from study_mode import StudyMode
from weaviate_client import WeaviateClient


warnings.filterwarnings("ignore", category=UserWarning, module="transformers")
warnings.filterwarnings("ignore", message=".*torchvision.*")
warnings.filterwarnings("ignore", message=".*image_processing.*")

load_dotenv()


st.set_page_config(page_title="Personal Knowledge AI", layout="wide")
st.title("📚 Personal Knowledge AI System")


@st.cache_resource
def load_pipeline():
    return RAGPipeline()


@st.cache_resource
def load_embedder():
    return Embedder()


def _extract_text_from_uploaded_file(uploaded_file) -> str:
    filename_lower = uploaded_file.name.lower()
    uploaded_file.seek(0)

    if filename_lower.endswith(".pdf"):
        reader = PdfReader(uploaded_file)
        text_parts = []
        for page in reader.pages:
            page_text = page.extract_text() or ""
            if page_text:
                text_parts.append(page_text)
        return " ".join(text_parts)

    if filename_lower.endswith(".docx"):
        document = Document(uploaded_file)
        return "\n".join(paragraph.text for paragraph in document.paragraphs)

    return ""


def process_uploaded_documents(files) -> tuple[int, int]:
    client = WeaviateClient()
    collection = client.get_collection()
    embedder = load_embedder()

    inserted_chunks = 0
    processed_files = 0

    progress = st.sidebar.progress(0)
    status = st.sidebar.empty()
    total = len(files)

    for i, uploaded_file in enumerate(files):
        status.text(f"Elaborazione {uploaded_file.name}...")
        text = clean_text(_extract_text_from_uploaded_file(uploaded_file))
        if not text:
            progress.progress((i + 1) / total)
            continue

        chunks = chunk_text(text)
        topic = uploaded_file.name.rsplit(".", 1)[0]

        with collection.batch.dynamic() as batch:
            for idx, chunk in enumerate(chunks):
                vector = embedder.embed([chunk])[0]
                batch.add_object(
                    properties={
                        "content": chunk,
                        "timestamp": get_rfc3339_timestamp(),
                        "topic": topic,
                        "source": uploaded_file.name,
                        "chunk_index": idx,
                    },
                    vector=vector,
                )

        inserted_chunks += len(chunks)
        processed_files += 1
        progress.progress((i + 1) / total)

    status.empty()
    client.close()
    return processed_files, inserted_chunks


def _format_source_timestamp(ts) -> str:
    if ts is None:
        return "Data sconosciuta"
    if isinstance(ts, str):
        return ts[:10]
    if hasattr(ts, "strftime"):
        return ts.strftime("%Y-%m-%d")
    return str(ts)


rag = load_pipeline()
study = StudyMode(rag)

st.sidebar.header("Configurazione")
connection_info = rag.weaviate.get_connection_info()
st.sidebar.info(f"Weaviate: {connection_info['target']} ({connection_info['mode']})")
st.sidebar.info(f"Ollama model: {rag.llm_model}")

try:
    stats = rag.collection.aggregate.over_all(total_count=True)
    st.sidebar.write(f"Chunk totali nel DB: {stats.total_count}")
except Exception as e:
    st.sidebar.warning(f"Impossibile leggere il conteggio chunk: {e}")

if st.sidebar.button("Verifica connessione Weaviate"):
    try:
        ready = rag.weaviate.client.is_ready()
        if ready:
            st.sidebar.success("Connessione Weaviate OK")
        else:
            st.sidebar.warning("Weaviate raggiungibile ma non pronto")
    except Exception as e:
        st.sidebar.error(f"Errore connessione Weaviate: {e}")

st.sidebar.header("Carica PDF")
uploaded_files = st.sidebar.file_uploader(
    "Seleziona uno o piu file (PDF o DOCX)",
    type=["pdf", "docx"],
    accept_multiple_files=True,
)

if uploaded_files and st.sidebar.button("Processa Documenti"):
    with st.sidebar:
        with st.spinner("Indicizzazione documenti in corso..."):
            processed_files, inserted_chunks = process_uploaded_documents(uploaded_files)
    st.sidebar.success(
        f"Caricati {processed_files} documenti. Chunk indicizzati: {inserted_chunks}."
    )

mode = st.sidebar.radio("Modalità", ["💬 Chat", "📖 Study"])

if mode == "💬 Chat":
    st.header("Chat con la tua conoscenza")
    user_query = st.text_input("Fai una domanda sui tuoi appunti ChatGPT:")

    if user_query:
        with st.spinner("Recupero informazioni e genero risposta..."):
            result = rag.ask(user_query)
            st.markdown("### Risposta")
            st.write(result["answer"])

            with st.expander("Fonti utilizzate"):
                for i, src in enumerate(result["sources"]):
                    ts_str = _format_source_timestamp(src.get("timestamp"))
                    topic = src.get("topic", "Senza topic")
                    st.markdown(f"**Fonte {i+1}** - {topic} ({ts_str})")
                    st.text(src.get("content", "")[:300] + "...")

elif mode == "📖 Study":
    st.header("Modalità Studio")
    tab1, tab2 = st.tabs(["Genera Domanda", "Valuta Risposta"])

    with tab1:
        st.subheader("Genera una domanda di ripasso")
        topic_filter = st.text_input("Argomento specifico (opzionale)")
        if st.button("Genera Domanda"):
            with st.spinner("Creo una domanda..."):
                question = study.generate_question(topic_filter if topic_filter else None)
                st.session_state['current_question'] = question
                st.markdown("### Domanda generata:")
                st.write(question)

    with tab2:
        st.subheader("Valuta la tua risposta")
        if 'current_question' in st.session_state:
            st.markdown(f"**Domanda:** {st.session_state['current_question']}")
            user_answer = st.text_area("La tua risposta:", height=150)
            if st.button("Valuta Risposta"):
                if user_answer.strip():
                    with st.spinner("Valutazione in corso..."):
                        feedback = study.evaluate_answer(
                            st.session_state['current_question'],
                            user_answer
                        )
                        st.markdown("### Feedback")
                        st.write(feedback)
                else:
                    st.warning("Inserisci una risposta prima di valutare.")
        else:
            st.info("Genera prima una domanda nella scheda 'Genera Domanda'.")