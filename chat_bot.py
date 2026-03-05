import os
import time
from dotenv import load_dotenv
import openai
from langchain_pinecone import PineconeVectorStore
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from pinecone import Pinecone
load_dotenv()
# LangSmith tracing: set LANGCHAIN_TRACING_V2=true in .env to see latency in smith.langchain.com

PINECONE_INDEX = os.getenv("PINECONE_INDEX", "pubmed-rag")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
TEMPERATURE = float(os.getenv("TEMPERATURE", 0.7))
MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")

# Connect to existing Pinecone index (use same embedding model as when upserting)
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
index = pc.Index(PINECONE_INDEX)
embeddings = OpenAIEmbeddings(model="text-embedding-3-large", api_key=OPENAI_API_KEY)
vector_store = PineconeVectorStore(index=index, embedding=embeddings)

# RAG chain: retrieve relevant docs → pass to LLM → generate answer
retriever = vector_store.as_retriever(search_kwargs={"k": 5})

RAG_PROMPT = """You are a helpful assistant that answers questions based on PubMed research articles.
Use ONLY the following context to answer with the reference URL. If the context doesn't contain relevant information, say so.

Context:
{context}

Question: {question}

Answer with the reference URL:"""

llm = ChatOpenAI(model=MODEL, temperature=TEMPERATURE, api_key=OPENAI_API_KEY)
rag_prompt = ChatPromptTemplate.from_template(RAG_PROMPT)


def format_docs(docs):
    parts = []
    for doc in docs:
        url = doc.metadata.get("url", "")
        cite = f"\n[Source: {url}]" if url else ""
        parts.append(doc.page_content + cite)
    return "\n\n---\n\n".join(parts)


rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | rag_prompt
    | llm
    | StrOutputParser()
)


def ask(question: str, max_retries: int = 3) -> str:
    """Ask a question and get an answer from the RAG system. Retries on OpenAI 500 errors."""
    for attempt in range(max_retries):
        try:
            return rag_chain.invoke(question)
        except openai.InternalServerError as e:
            if attempt < max_retries - 1:
                wait = 2 ** attempt  # 1s, 2s, 4s
                print(f"  OpenAI server error, retrying in {wait}s... ({attempt + 1}/{max_retries})")
                time.sleep(wait)
            else:
                raise RuntimeError(
                    "OpenAI servers are temporarily unavailable. Please try again in a few minutes."
                ) from e


if __name__ == "__main__":
    print("PubMed RAG Chatbot - Ask questions about the research articles")
    print("Index:", PINECONE_INDEX)
    if os.getenv("LANGCHAIN_TRACING_V2", "").lower() == "true":
        print("LangSmith tracing ON - view latency at https://smith.langchain.com")
    print("Type 'quit' to exit\n")

    while True:
        question = input("Your question: ").strip()
        if not question or question.lower() in ("quit", "exit", "q"):
            break
        print(f"A: {ask(question)}\n")
