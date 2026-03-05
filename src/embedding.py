import os
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX = os.getenv("PINECONE_INDEX", "pubmed-rag")

# text-embedding-3-large dimension
EMBEDDING_DIM = 3072


def embed_and_upsert(documents, index_name=None):
    """
    Embed chunks and upsert to Pinecone.
    documents: list of LangChain Documents (from chunk_documents)
    """
    index_name = index_name or PINECONE_INDEX
    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-large", # 3072 dimensions for text-embedding-3-large
        api_key=OPENAI_API_KEY,
    )
    pinecone = Pinecone(api_key=PINECONE_API_KEY)

    # Create index only if it doesn't exist
    existing_indexes = [idx.name for idx in pinecone.list_indexes()]
    if index_name not in existing_indexes:
        print(f"Creating Pinecone index '{index_name}'...")
        pinecone.create_index(
            name=index_name,
            dimension=EMBEDDING_DIM,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
    else:
        print(f"Using existing index '{index_name}'")

    print(f"Embedding and upserting {len(documents)} chunks to Pinecone...")
    vector_store = PineconeVectorStore.from_documents(
        documents=documents,
        embedding=embeddings,
        index_name=index_name,
    )
    print("Done!")
    return vector_store


if __name__ == "__main__":
    # For standalone testing: load, chunk, then embed
    import pandas as pd
    from src.chunking import chunk_documents

    documents = pd.read_excel("data/PubMed_resultsx.xlsx")
    chunks = chunk_documents(documents)
    embed_and_upsert(chunks)