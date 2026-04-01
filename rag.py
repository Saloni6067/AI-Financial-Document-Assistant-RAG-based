from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_ollama import ChatOllama

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


def process_pdf(file_path):
    loader = PyPDFLoader(file_path)
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    chunks = splitter.split_documents(documents)
    vector_db = FAISS.from_documents(chunks, embedding_model)
    return vector_db


def ask_question(vector_db, question, top_k=3):
    retriever = vector_db.as_retriever(search_kwargs={"k": top_k})

    # Use the public API instead of the private method
    docs = retriever.invoke(question)

    context = "\n\n".join(doc.page_content for doc in docs)

    llm = ChatOllama(model="mistral")

    prompt = f"""
Answer the question based ONLY on the context below.

Context:
{context}

Question:
{question}
"""

    response = llm.invoke(prompt)

    # ChatOllama usually returns AIMessage with .content
    return getattr(response, "content", str(response)).strip()