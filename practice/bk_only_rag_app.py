from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langsmith.wrappers import wrap_openai
from openai import OpenAI
from dotenv import load_dotenv
import os


def load_all_pdfs(folder_name): #Load all pdf inside the folder
    folder_path = Path(folder_name)
    pdf_files = sorted(folder_path.glob("*.pdf"))
    if not pdf_files:
        raise RuntimeError(f"No PDF files found in: {folder_path}")
    documents =[]
    for pdf_file in pdf_files:
        print(f"Loading: {pdf_file.name}")
        loader = PyPDFLoader(str(pdf_file))
        documentContent = loader.load()
        documents.extend(documentContent)
    return documents

def content_splitters(content): #document text splitter
    splitter = RecursiveCharacterTextSplitter(chunk_size=80, chunk_overlap=10)
    chunks = splitter.split_documents(content)
    print("No of Chuks: ", len(chunks))
    return chunks

def content_store_to_vector_db(chunks):   #Embeddings and Vector Store
    apiKey = os.getenv("OPENAI_API_KEY")
    openai_embeddings = OpenAIEmbeddings(model="text-embedding-3-small", api_key=apiKey)
    chunk_texts = [chunk.page_content for chunk in chunks]
    vectors = openai_embeddings.embed_documents(chunk_texts)
    print("chunks converted into vectors")
    vector_store = InMemoryVectorStore.from_texts(chunk_texts, openai_embeddings)
    vector_store.dump("my_store")
    print("All vectors embedding are stored in store and saved in my_store")

def load_localvector_db():
    apiKey = os.getenv("OPENAI_API_KEY")
    openai_embeddings = OpenAIEmbeddings(model="text-embedding-3-small", api_key=apiKey)
    vector_store = InMemoryVectorStore.load("my_store", embedding=openai_embeddings)
    return vector_store

def fetch_context(query_input):
    store = load_localvector_db()
    retriever = store.as_retriever(search_kwargs = {"k":5})
    results = retriever.invoke(query_input)
    context = "\n".join(r.page_content for r in results)
    return context

def ask_openai(context, question):
    
    if(os.getenv('OPENAI_API_KEY')):
        client = wrap_openai(OpenAI())
        prompt = "Use only this text:\n" + context + "\n\nQuestion: \n\n" + question
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role":"user", "content": prompt}]
        )
        print("Open AI Response: \n", response.choices[0].message.content)
    else:
        print("No OPEN_API_KEY set. Here is the RAG text found\n\n", context)


def main():
    load_dotenv()
    folder = Path(__file__).resolve().parent
    content = load_all_pdfs(folder)
    print(f"\nLoaded {len(content)} pages from {len(list(folder.glob('*.pdf')))} PDF files.")

    for page_number, page in enumerate(content, start=1):
        print(f"\nPage {page_number}")
        print(f"Source: {page.metadata.get('source', 'unknown')}")
        # print(page.page_content)

    content_chunks = content_splitters(content)
    content_store_to_vector_db(content_chunks)
    input_question = input("Enter your question: \n")
    document_context = fetch_context (input_question)
    print("Document Context: \n\n",document_context)
    print("Question: \n\n", input_question)
    ask_openai(document_context, input_question)

if __name__ == "__main__":
    main()






