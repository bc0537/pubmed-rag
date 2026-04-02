import os
import time
from dotenv import load_dotenv
from langchain_pinecone import PineconeVectorStore
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from pinecone import Pinecone

load_dotenv()

# --- Config ---
PINECONE_INDEX = os.getenv("PINECONE_INDEX")
LLM_MODEL = os.getenv("LLM_MODEL") 
TEMPERATURE = float(os.getenv("TEMPERATURE")) 
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL")
PINECONE_NAMESPACE = os.getenv("PINECONE_NAMESPACE")
# --- Connection ---
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
index = pc.Index(PINECONE_INDEX)
embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
vector_store = PineconeVectorStore(index=index, 
                                   embedding=embeddings, 
                                   namespace=PINECONE_NAMESPACE)

# --- Better Retriever ---
# We use a score_threshold to ignore chunks that are mathematically irrelevant
retriever = vector_store.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={"k": 5, "score_threshold": 0.5} 
)

# --- Improved Prompt Strategy ---
# Using XML tags helps the LLM distinguish between different research papers
SYSTEM_PROMPT = """You are a medical research assistant. Use the provided PubMed context to answer the user's question.

STRICT RULES:
1. ONLY use the provided context. Do not use outside knowledge.
2. For every claim, cite the PMID or Source URL directly in the sentence.
3. If the answer isn't in the context, say: "Based on the available research in the database, I cannot answer this."
4. Format the output with clear bullet points if multiple papers are used.

CONTEXT:
{context}"""

prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", "{question}"),
])

llm = ChatOpenAI(model=LLM_MODEL, temperature=TEMPERATURE)

def format_docs_enhanced(docs):
    """Formats docs with clear separators so the LLM knows which paper is which."""
    if not docs:
        return "No relevant research papers found."
    
    formatted = []
    for i, doc in enumerate(docs):
        metadata = doc.metadata
        chunk_text = f"""
        --- DOCUMENT {i+1} ---
        PMID: {metadata.get('pmid', 'N/A')}
        TITLE: {metadata.get('title', 'N/A')}
        URL: {metadata.get('url', 'N/A')}
        CONTENT: {doc.page_content}
        """
        formatted.append(chunk_text)
    return "\n".join(formatted)

# --- The Chain ---
rag_chain = (
    {"context": retriever | format_docs_enhanced, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

def ask(question: str):
    try:
        return rag_chain.invoke(question)
    except Exception as e:
        return f"Error connecting to AI: {str(e)}"

if __name__ == "__main__":
    print(f"🚀 Expert PubMed RAG System Active [Index: {PINECONE_INDEX}]")
    while True:
        user_input = input("\n🔍 Enter medical query (or 'exit'): ").strip()
        if user_input.lower() in ("exit", "quit"): break
        print(f"\n💡 RESPONSE:\n{ask(user_input)}")