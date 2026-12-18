import hashlib
import os
import tempfile

import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langsmith.wrappers import wrap_openai
from openai import OpenAI


APP_FOLDER = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(APP_FOLDER, ".env"))

ANSWER_PROMPT = """Answer using only the PDF context below.
If the answer is not in the context, say that it was not found in the PDFs.

Context:
{context}

Question:
{question}
"""


def configure_langsmith():
    if os.getenv("LANGSMITH_TRACING", "").lower() != "true":
        return

    os.environ["LANGCHAIN_TRACING_V2"] = "true"

    if os.getenv("LANGSMITH_API_KEY"):
        os.environ.setdefault("LANGCHAIN_API_KEY", os.environ["LANGSMITH_API_KEY"])

    if os.getenv("LANGSMITH_PROJECT"):
        os.environ.setdefault("LANGCHAIN_PROJECT", os.environ["LANGSMITH_PROJECT"])


configure_langsmith()
st.set_page_config(page_title="PDF Chatbot", page_icon="📄", layout="centered")


def load_theme():
    css_path = os.path.join(APP_FOLDER, "styles.css")
    with open(css_path, encoding="utf-8") as css_file:
        st.markdown(
            "<style>" + css_file.read() + "</style>",
            unsafe_allow_html=True,
        )


def initialize_session():
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "vector_store" not in st.session_state:
        st.session_state.vector_store = None
    if "indexed_files" not in st.session_state:
        st.session_state.indexed_files = set()
    if "indexed_chunk_count" not in st.session_state:
        st.session_state.indexed_chunk_count = 0


def file_id(uploaded_file):
    content = uploaded_file.getvalue()
    identity = uploaded_file.name.encode("utf-8") + b"\0" + content
    return hashlib.sha256(identity).hexdigest()


def uploaded_ids(uploaded_files):
    return {file_id(pdf) for pdf in uploaded_files or []}


def reset_index():
    st.session_state.vector_store = None
    st.session_state.indexed_files = set()
    st.session_state.indexed_chunk_count = 0


def load_pdf_pages(uploaded_file):
    """Save the upload temporarily because PyPDFLoader reads from a file path."""
    temporary_path = None

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
            temp_file.write(uploaded_file.getvalue())
            temporary_path = temp_file.name

        documents = PyPDFLoader(temporary_path).load()
        pages = []
        for document in documents:
            text = document.page_content.strip()
            if text:
                page_number = document.metadata.get("page", 0) + 1
                pages.append((page_number, text))
        return pages
    except Exception as exc:
        st.error(f"Could not read {uploaded_file.name}: {exc}")
        return []
    finally:
        if temporary_path and os.path.exists(temporary_path):
            os.remove(temporary_path)


def index_pdfs(uploaded_files, api_key):
    """Extract PDF text, split it into chunks, and add it to the vector store."""
    all_chunks = []
    all_metadata = []
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )

    for pdf in uploaded_files:
        current_id = file_id(pdf)
        if current_id in st.session_state.indexed_files:
            continue

        for page_number, page_text in load_pdf_pages(pdf):
            chunks = splitter.split_text(page_text)
            all_chunks.extend(chunks)
            all_metadata.extend(
                {"source": pdf.name, "page": page_number} for _ in chunks
            )

        st.session_state.indexed_files.add(current_id)

    if not all_chunks:
        return

    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        api_key=api_key,
    )

    if st.session_state.vector_store is None:
        st.session_state.vector_store = InMemoryVectorStore.from_texts(
            texts=all_chunks,
            embedding=embeddings,
            metadatas=all_metadata,
        )
    else:
        st.session_state.vector_store.add_texts(
            texts=all_chunks,
            metadatas=all_metadata,
        )

    st.session_state.indexed_chunk_count += len(all_chunks)


def source_text(documents):
    """Format document names and pages for the chat caption."""
    sources = {}
    for document in documents:
        name = document.metadata.get("source", "Unknown source")
        page = document.metadata.get("page")
        sources.setdefault(name, set())
        if page is not None:
            sources[name].add(page)

    parts = []
    for name, pages in sources.items():
        if pages:
            page_numbers = ", ".join(f"page {page}" for page in sorted(pages))
            parts.append(f"{name} - {page_numbers}")
        else:
            parts.append(name)
    return " | ".join(parts)


def ask_question(question, api_key):
    retriever = st.session_state.vector_store.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 10, "fetch_k": 50},
    )
    documents = retriever.invoke(question)

    context = "\n\n".join(
        f"[{doc.metadata.get('source', 'Unknown source')} - "
        f"Page {doc.metadata.get('page', 'unknown')}]\n{doc.page_content}"
        for doc in documents
    )

    client = wrap_openai(OpenAI(api_key=api_key))
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0,
        messages=[
            {
                "role": "user",
                "content": ANSWER_PROMPT.format(
                    context=context,
                    question=question,
                ),
            }
        ],
        langsmith_extra={
            "run_name": "PDF chatbot answer",
            "tags": ["pdf-rag", "openai"],
            "metadata": {
                "model": "gpt-4o-mini",
                "retrieved_document_count": len(documents),
            },
        },
    )

    answer = response.choices[0].message.content or ""
    return answer, source_text(documents)


def render_chat(api_key):
    header_left, header_right = st.columns([5, 1])
    with header_left:
        st.subheader("Chat")
    with header_right:
        if st.button("Clear chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and message.get("sources"):
                st.caption(f"Sources: {message['sources']}")

    question = st.chat_input("Ask a question about your PDFs...")
    if not question:
        return

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        if st.session_state.vector_store is None:
            answer = "Please upload at least one PDF first."
            sources = ""
            st.warning(answer)
        else:
            with st.spinner("Thinking..."):
                answer, sources = ask_question(question, api_key)
            st.markdown(answer)
            if sources:
                st.caption(f"Sources: {sources}")

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )


def main():
    load_theme()
    st.title("📄 PDF Chatbot")
    st.markdown(
        '<p class="hero-sub">Upload your documents and ask anything. '
        "Answers are grounded in your PDFs, with sources.</p>",
        unsafe_allow_html=True,
    )

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        st.error("OPENAI_API_KEY is not set.")
        st.stop()

    initialize_session()

    st.subheader("PDF Documents")
    uploaded_files = st.file_uploader(
        "Upload PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    current_ids = uploaded_ids(uploaded_files)
    if current_ids != st.session_state.indexed_files:
        reset_index()
        if not uploaded_files:
            st.session_state.messages = []

    if uploaded_files:
        with st.spinner("Indexing uploaded PDF(s)..."):
            index_pdfs(uploaded_files, api_key)

    st.metric("Indexed chunks", st.session_state.indexed_chunk_count)
    st.divider()
    render_chat(api_key)


if __name__ == "__main__":
    main()
