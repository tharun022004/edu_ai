import os
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

# Ensure data folder exists
os.makedirs("data", exist_ok=True)

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
DB_PATH = "data/faiss_index"

def process_and_store_content(text: str, subject: str, chapter: str):
    try:
        # 1. Split text
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=400,
            chunk_overlap=80
        )
        chunks = text_splitter.split_text(text)
        
        # 2. Add metadata
        metadatas = [{"subject": subject, "chapter": chapter} for _ in chunks]
        
        # 3. Store in FAISS
        if os.path.exists(DB_PATH):
            vector_db = FAISS.load_local(DB_PATH, embeddings, allow_dangerous_deserialization=True)
            vector_db.add_texts(texts=chunks, metadatas=metadatas)
        else:
            vector_db = FAISS.from_texts(texts=chunks, embedding=embeddings, metadatas=metadatas)
        
        # 4. Save DB
        vector_db.save_local(DB_PATH)

        print(f"Stored {len(chunks)} chunks for {subject} - {chapter}")
        
        return len(chunks)

    except Exception as e:
        print(f"Error storing content: {e}")
        return 0