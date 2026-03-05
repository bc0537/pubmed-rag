import pandas as pd
from src.chunking import chunk_documents
from src.embedding import embed_and_upsert

# Pipeline: Load → Chunk → Embed → Pinecone

print("1. Reading documents...")
documents = pd.read_excel("data/PubMed_resultsx.xlsx")
print(f"   Loaded {len(documents)} articles")

print("2. Chunking documents...")
chunks = chunk_documents(documents)
print(f"   Created {len(chunks)} chunks")

print("3. Embedding and upserting to Pinecone...")
vector_store = embed_and_upsert(chunks)

print("Testing the vector store...")
results = vector_store.similarity_search(
    "How does PDK4 influence metabolic reprogramming?", 
    k=3, 
    filter={"journal": "Acta biochimica et biophysica Sinica"}
)
for res in results:
    print(f"Title: {res.metadata['title']}")
    print(f"Source: {res.metadata['url']}\n")

print("   Pipeline complete!")