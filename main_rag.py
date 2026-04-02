import pandas as pd
from src_rag.data_cleaning import DataCleaning
from src_rag.chunking import chunk_documents
from src_rag.embedding import embed_and_upsert_enhanced

cleaned_data_path = "data/cleaned_data.csv"

# Pipeline: Load → Chunk → Embed → Pinecone

print("1. Reading documents...")
documents = pd.read_excel("data/PubMed_resultsx.xlsx")
print(f"   Loaded {len(documents)} articles and shape is {documents.shape[0]}")

print("2. Cleaning data...")
cleaner = DataCleaning(documents, columns_to_drop=['Keywords'])
cleaned_df = cleaner.clean_dataframe()

cleaned_df.to_csv(cleaned_data_path, index=False)
print(f"Data Cleaning: Successfully cleaned dataframe and shape is {cleaned_df.shape}")
print(f"Data Cleaning: Successfully saved cleaned dataframe to {cleaned_data_path}")

print("3. Chunking documents...")
chunks = chunk_documents(cleaned_df)
print(f"   Created {len(chunks)} chunks")

print("4. Embedding and upserting to Pinecone...")
vector_store = embed_and_upsert_enhanced(chunks)

print("Testing the vector store...")
results = vector_store.similarity_search(
    "How does PDK4 influence metabolic reprogramming?", 
    k=1, 
    filter={"journal": "Acta biochimica et biophysica Sinica"}
)
for res in results:
    print(f"Title: {res.metadata['title']}")
    print(f"Source: {res.metadata['url']}\n")

print("   Pipeline complete!")