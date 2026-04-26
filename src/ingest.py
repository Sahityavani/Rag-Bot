import os

from langchain_community.document_loaders import PyPDFLoader, TextLoader, Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings


def load_documents(folder_path):
    documents = []

    print("📂 Loading documents...")

    for file in os.listdir(folder_path):
        path = os.path.join(folder_path, file)

        if file.endswith(".pdf"):
            loader = PyPDFLoader(path)

        elif file.endswith(".txt"):
            loader = TextLoader(path, encoding="utf-8")

        elif file.endswith(".docx"):
            loader = Docx2txtLoader(path)

        else:
            continue

        docs = loader.load()

        for doc in docs:
            doc.metadata["source"] = file

        documents.extend(docs)

    print(f"✅ Loaded {len(documents)} pages")
    return documents


def chunk_documents(documents):
    print("✂️ Splitting documents...")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )

    chunks = splitter.split_documents(documents)

    print(f"✅ Created {len(chunks)} chunks")
    return chunks


def create_vector_store(chunks):
    print("🧠 Creating vector store...")

    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    db = FAISS.from_documents(chunks, embeddings)

    db.save_local("vectorstore")

    print("✅ Vector store saved")


if __name__ == "__main__":
    docs = load_documents("data")

    if not docs:
        print("❌ No documents found in 'data' folder")
        exit()

    chunks = chunk_documents(docs)
    create_vector_store(chunks)

    print("🎉 Ingestion completed!")