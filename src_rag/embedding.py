import os
import uuid
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec
from dotenv import load_dotenv

load_dotenv()

# --- Config ---
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX = os.getenv("PINECONE_INDEX", "pubmed-rag")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL")
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM"))
NAMESPACE = "med-research-v1"  # Organized data management

def embed_and_upsert_enhanced(documents, index_name=None, batch_size=100):
    """
    Enhanced upsert with batching, unique IDs, and namespaces.
    """
    index_name = index_name or PINECONE_INDEX
    pc = Pinecone(api_key=PINECONE_API_KEY)
    
    # 1. Initialize Embeddings with higher request limits
    embeddings = OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        openai_api_key=OPENAI_API_KEY,
        chunk_size=1000 # Matches OpenAI's internal batching
    )

    # 2. Check/Create Index (Standard logic)
    if index_name not in [idx.name for idx in pc.list_indexes()]:
        pc.create_index(
            name=index_name,
            dimension=EMBEDDING_DIM,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
    
    # 3. Initialize VectorStore without data first
    vector_store = PineconeVectorStore(
        index_name=index_name, 
        embedding=embeddings, 
        namespace=NAMESPACE
    )
    print("Pinecone Vector Store initialized successfully")

    # 4. Manual Batching & ID Generation
    print(f"🚀 Processing {len(documents)} chunks in batches of {batch_size}...")
    
    for i in range(0, len(documents), batch_size):
        batch = documents[i : i + batch_size]
        
        # Create deterministic IDs so re-running doesn't create duplicates
        # Format: PMID_Index (e.g., 41607205_0)
        ids = [
            f"{doc.metadata.get('pmid', 'unknown')}_{i + j}" 
            for j, doc in enumerate(batch)
        ]
        
        # Upsert the batch
        vector_store.add_documents(documents=batch, ids=ids)
        print(f"✅ Upserted batch {i//batch_size + 1}/{(len(documents)//batch_size)+1}")

    print("⭐ Done! Your index is ready.")
    return vector_store

# if __name__ == "__main__":
#     # Your existing loading/chunking logic
#     import pandas as pd
#     from src_rag.chunking import chunk_documents

#     df = pd.read_excel("data/PubMed_resultsx.xlsx")
#     chunks = chunk_documents(df)
    
#     embed_and_upsert_enhanced(chunks)