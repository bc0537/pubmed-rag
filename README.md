# PubMed RAG

A RAG (Retrieval-Augmented Generation) system that scrapes PubMed articles, embeds them in Pinecone, and answers questions using an LLM with cited sources.

## What It Does

1. **Scrape** – Fetches articles from PubMed via the NCBI Entrez API based on journal topics and date range
2. **Chunk** – Splits articles into ~1000-token chunks with overlap
3. **Embed** – Uses OpenAI `text-embedding-3-large` to create vector embeddings
4. **Store** – Upserts chunks to a Pinecone vector index
5. **Query** – Chatbot retrieves relevant chunks from Pinecone and answers questions with cited PubMed URLs

## Prerequisites

- Python 3.11+
- API keys: OpenAI, Pinecone
- Optional: LangSmith (for tracing)

## Clone & Install

```bash
# Clone the repository
git clone <repository-url>
cd PubMed_Rag

# Create and activate a virtual environment
python -m venv venv
source venv/bin/activate   # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Configuration

1. Copy the example env file and fill in your keys:

```bash
cp .env.example .env
```

2. Edit `.env` with your values:

| Variable            | Description                                           |
| ------------------- | ----------------------------------------------------- |
| `OPENAI_API_KEY`    | OpenAI API key (required for embeddings and LLM)      |
| `PINECONE_API_KEY`  | Pinecone API key                                      |
| `PINECONE_INDEX`    | Pinecone index name (default: `pubmed-rag`)           |
| `LLM_MODEL`         | Chat model (default: `gpt-4o-mini`)                   |
| `TOPICS_LIST`       | Python list of journal names to search                |
| `DATE_RANGE`        | PubMed date filter (e.g. `2022/01/01:2026/02/01[dp]`) |
| `NUMBER_OF_RECORDS` | Max articles per topic (default: 15)                  |
| `EMAIL`             | Email for NCBI Entrez (required)                      |

## Usage

### 1. (Optional) Generate topic list

Use `notebooks/topics_list.ipynb` to sample journals from `data/jlist.csv` and copy the list into `TOPICS_LIST` in `.env`.

### 2. Scrape PubMed articles

```bash
python -m src.data_scraping
```

Saves results to `data/PubMed_resultsx.xlsx`.

### 3. Chunk, embed, and upsert to Pinecone

```bash
python main.py
```

Loads the Excel file, chunks documents, embeds with OpenAI, and upserts to Pinecone. Creates the index if it does not exist.

### 4. Run the chatbot

```bash
python chat_bot.py
```

Ask questions in natural language. The bot retrieves relevant chunks from Pinecone and answers with cited PubMed URLs. Type `quit` to exit.

## Project Structure

```
PubMed_Rag/
├── chat_bot.py          # RAG chatbot (retrieve → LLM → answer)
├── main.py              # Pipeline: load → chunk → embed → Pinecone
├── src/
│   ├── data_scraping.py # PubMed fetch via Entrez
│   ├── chunking.py      # Document chunking
│   └── embedding.py     # Embed & upsert to Pinecone
├── notebooks/
│   ├── topics_list.ipynb   # Generate topic list from jlist.csv
│   └── validation_pmc.ipynb # Data validation
├── data/                # Scraped articles (Excel), jlist.csv
├── .env.example
├── requirements.txt
└── README.md
```

## Tech Stack

- **LangChain** – RAG chain, prompts, document loaders
- **OpenAI** – Embeddings (`text-embedding-3-large`), chat (`gpt-4o-mini`)
- **Pinecone** – Vector store
- **Biopython** – PubMed Entrez API
- **pandas** – Data handling

Version 1.0.0
Created by Bhanu Prasad Ch
