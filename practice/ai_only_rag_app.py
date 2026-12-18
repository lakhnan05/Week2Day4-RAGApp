from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langsmith.wrappers import wrap_openai
from openai import OpenAI
from dotenv import load_dotenv
import os

STORE_PATH = Path(__file__).resolve().parent / "my_store"

def load_all_pdfs(folder_name): #Load all pdf inside the folder
    folder_path = Path(folder_name)
    if not folder_path.is_dir():
        raise NotADirectoryError(f"Folder not found: {folder_path}")
    pdf_files = sorted(
        path
        for path in folder_path.iterdir()
        if path.is_file() and path.suffix.lower() == ".pdf"
    )
    if not pdf_files:
        raise RuntimeError(f"No PDF files found in: {folder_path}")
    documents =[]
    for pdf_file in pdf_files:
        loaded = PyPDFLoader(str(pdf_file)).load()
        documents.extend(
            document
            for document in loaded
            if document.page_content and document.page_content.strip()
        )
    if not documents:
        raise RuntimeError("No PDF content with extractable text was found.")
    return documents

def content_splitters(content): #document text splitter
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    chunks = splitter.split_documents(content)
    print("No of Chuks: ", len(chunks))
    return chunks

def content_store_to_vector_db(chunks):   #Embeddings and Vector Store
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set.")
    openai_embeddings = OpenAIEmbeddings(model="text-embedding-3-small", api_key=api_key)
    chunk_texts = [chunk.page_content for chunk in chunks]
    chunk_metadatas = [chunk.metadata for chunk in chunks]
    print("chunks converted into vectors")
    vector_store = InMemoryVectorStore.from_texts(
        texts=chunk_texts,
        embedding=openai_embeddings,
        metadatas=chunk_metadatas,
    )
    vector_store.dump(str(STORE_PATH))
    print("All vectors embedding are stored in store and saved in my_store")

def load_localvector_db():
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set.")
    openai_embeddings = OpenAIEmbeddings(model="text-embedding-3-small", api_key=api_key)
    if not STORE_PATH.is_file():
        raise FileNotFoundError(f"Vector store not found: {STORE_PATH}")
    vector_store = InMemoryVectorStore.load(str(STORE_PATH), embedding=openai_embeddings)
    return vector_store

def fetch_context(query_input):
    store = load_localvector_db()
    retriever = store.as_retriever(search_kwargs = {"k":5})
    results = retriever.invoke(query_input)

    context_parts = []
    source_pages = {}
    for result in results:
        source_path = result.metadata.get("source", "Unknown source")
        source_name = Path(source_path).name if source_path != "Unknown source" else source_path
        page = result.metadata.get("page")

        if source_name not in source_pages:
            source_pages[source_name] = set()
        if page is not None:
            source_pages[source_name].add(int(page) + 1)

        page_label = f"Page {int(page) + 1}" if page is not None else "Page unknown"
        context_parts.append(
            f"[{source_name} - {page_label}]\n{result.page_content}"
        )

    sources = []
    for source_name, pages in source_pages.items():
        sorted_pages = sorted(pages)
        if sorted_pages:
            page_labels = ", ".join(f"page {page}" for page in sorted_pages)
            sources.append(f"{source_name} - {page_labels}")
        else:
            sources.append(source_name)

    return "\n\n".join(context_parts), " | ".join(sources)

def ask_openai(context, sources, question):
    
    if(os.getenv('OPENAI_API_KEY')):
        client = wrap_openai(OpenAI())
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            temperature=0.7,
            messages=[
                {
                    "role":"system",
                    "content": (
                        "Answer only from the provided context. "
                        "If the context is insufficient, say that the answer "
                        "cannot be determined from the documents."
                    ),
                },
                {   
                    "role": "user",
                    "content": f"Context:\n{context}\n\nQuestion:\n{question}",
                }
            ]
        )
        answer = response.choices[0].message.content
        print("Open AI Response: \n", answer)
        print("Sources:", sources)
        return answer, sources
    else:
        print("No OPENAI_API_KEY set. Here is the RAG text found\n\n", context)
        return context, sources


def main():
    load_dotenv()
    folder = Path(__file__).resolve().parent / "documents"
    content = load_all_pdfs(folder)
    print(f"\nLoaded {len(content)} pages from {len(list(folder.glob('*.pdf')))} PDF files.")

    for page_number, page in enumerate(content, start=1):
        print(f"\nPage {page_number}")
        print(f"Source: {page.metadata.get('source', 'unknown')}")
        # print(page.page_content)

    content_chunks = content_splitters(content)
    content_store_to_vector_db(content_chunks)
    input_question = input("Enter your question: \n")
    document_context, sources = fetch_context(input_question)
    print("Document Context: \n\n",document_context)
    print("Question: \n\n", input_question)
    answer, sources = ask_openai(document_context, sources, input_question)

if __name__ == "__main__":
    main()






