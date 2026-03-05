import pandas as pd
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_documents(documents):
    df = documents.fillna("")  # Prevent "nan" in chunks
    raw_documents = []
    for index, row in df.iterrows():
        page_content = (
            f"ARTICLE TITLE: {row['Title']}\n"
            f"JOURNAL: {row['Journal']}\n"
            f"ABSTRACT: {row['Abstract']}\n"
            f"KEYWORDS: {row['Keywords']}"
        )
    
        metadata = {
            "pmid": str(row['PMID']),
            "title": row['Title'],
            "journal": row['Journal'],
            "url": row['URL'],
            "authors": row['Authors'],
            "row_index": index
        }
        doc = Document(page_content=page_content, metadata=metadata)
        raw_documents.append(doc)

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    final_chunks = text_splitter.split_documents(raw_documents)
    return final_chunks

if __name__ == "__main__":
    # test the chunking function
    documents = pd.read_excel("data/PubMed_resultsx.xlsx")
    chunks = chunk_documents(documents=documents)
    print(f"Chunks: {len(chunks)}")