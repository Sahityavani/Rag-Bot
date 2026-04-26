from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

# Load embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)

# Load vector DB
db = FAISS.load_local(
    "vectorstore",
    embeddings,
    allow_dangerous_deserialization=True
)

print("Q&A Bot Ready! Type 'exit' to quit.\n")

# Similarity threshold (IMPORTANT FIX)
SIMILARITY_THRESHOLD = 0.75

while True:
    query = input("Ask: ")

    if query.lower() == "exit":
        break

    # Get docs WITH scores
    docs_with_score = db.similarity_search_with_score(query, k=3)

    # Filter good matches only
    filtered_docs = [
        doc for doc, score in docs_with_score
        if score < SIMILARITY_THRESHOLD
    ]

    print("\nAnswer:\n")

    if not filtered_docs:
        print("❌ Answer not found in the document.")
        continue

    # Build context
    context = ""
    sources = []

    for doc, score in docs_with_score:
        if score < SIMILARITY_THRESHOLD:
            context += doc.page_content + "\n\n"
            sources.append(f"{doc.metadata.get('source','Unknown')} - Page {doc.metadata.get('page','N/A')}")

    # Simple answer (you can upgrade with GPT later)
    print(context[:800])

    print("\n📌 Sources:")
    for s in sources:
        print(s)