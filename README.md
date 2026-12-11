# RetailOps Intelligence

A conversational Retrieval-Augmented Generation (RAG) assistant for a fictional retail and e-commerce business. It answers questions about products, returns, shipping, inventory, and customer support using a Markdown knowledge base, local embeddings, ChromaDB, and a Groq-hosted language model. The user interface is built with Gradio.

> **Project status:** Development prototype. The core ingestion and question-answering paths are implemented. Automated test coverage and quantitative RAG evaluation are future work.

## Features

- Indexes Markdown business documents into a persistent ChromaDB collection.
- Generates embeddings locally with `sentence-transformers/all-MiniLM-L6-v2`.
- Uses semantic similarity retrieval to select relevant knowledge-base chunks.
- Uses recent messages to contextualize follow-up questions and answer from user-provided conversation details.
- Keeps conversation history separate from retrieved business-document context in the answer prompt.
- Displays the source documents used for each answer.
- Uses Gradio for chat, Enter-key submission, clearing the conversation, and source display.
- Keeps the Gradio share tunnel disabled by default; the app launches locally.

## Architecture and request flow

The project has two independent workflows: knowledge ingestion and question answering.

### Knowledge ingestion

```mermaid
flowchart LR
    A[Markdown files] --> B[Discover and validate]
    B --> C[Attach source metadata and content hash]
    C --> D[Split into overlapping chunks]
    D --> E[Generate deterministic chunk IDs]
    E --> F[Create normalized local embeddings]
    F --> G[Upsert chunks into persistent ChromaDB]
```

`src/ingestion/index_knowledge_base.py` coordinates indexing. The loader discovers Markdown files recursively, validates that they are readable and non-empty, and records metadata such as source path, category, file type, and content hash. The chunker uses a recursive splitter with an 800-character target and 150-character overlap, and records chunk metadata including index and start position.

The vector store uses deterministic chunk IDs to update existing records. Re-indexing updates each active source, removes stale chunks for that source, and removes records for sources no longer present in the knowledge-base directory. Keep the Markdown source files safe before re-indexing; the local Chroma database is generated data and is excluded from Git.

### Question answering

```mermaid
flowchart TD
    A[User question and Gradio chat history] --> B[Format recent history]
    B --> C{History available?}
    C -- Yes --> D[Groq contextualizes the question]
    C -- No --> E[Use original question for retrieval]
    D --> F[Semantic search in ChromaDB]
    E --> F
    F --> G[Format retrieved chunks and source metadata]
    G --> H[Answer prompt receives original question, history, and KB context separately]
    B --> H
    A --> H
    H --> I[Groq generates answer]
    I --> J[Gradio displays answer and retrieved sources]
```

At each turn, `src/ui/gradio_app.py` receives the textbox value and Chatbot history. `format_chat_history()` accepts Gradio text blocks as well as plain strings, excludes the welcome message, and keeps at most the latest 20 messages. The formatted history goes to `src/pipeline/rag_chain.py`.

If history exists, `contextualize_question()` uses the contextualization prompt to rewrite the latest question as a standalone retrieval query. Without history, it uses the original question directly. The retriever currently performs ChromaDB similarity search with `k=4`; MMR and reranking are not implemented.

The final answer prompt receives three distinct values: the **original user question**, **conversation history**, and **retrieved knowledge-base context**. This lets the assistant use conversation history for personal details and references while grounding business facts in retrieved documents. Retrieved source paths and chunks are returned to the UI for display.

A turn with history can make two Groq calls: one to contextualize the retrieval query and one to generate the answer. A first turn skips contextualization and makes the answer-generation call.

## Repository layout

```text
RetailOps-RAG/
├── data/knowledge_base/
│   ├── products/                 # Smartphone and accessory information
│   ├── policies/                 # Returns and shipping policies
│   └── operations/               # Inventory and customer-support procedures
├── storage/chroma_db/            # Generated local vector database (Git-ignored)
├── src/
│   ├── ingestion/                # Loading, chunking, embeddings, indexing, inspection
│   ├── retrieval/                # ChromaDB retrieval and retrieval inspection
│   ├── pipeline/                 # Prompts and conversational RAG chain
│   ├── ui/                       # Gradio application and chat-history formatting
│   └── config.py                 # Paths and model/retrieval configuration
├── tests/                        # Dependency-free chat-history unit tests
├── .env.example                  # Safe environment-variable template
├── .gitignore
├── requirements.txt
└── README.md
```

### Main modules

| Module | Responsibility |
|---|---|
| `src/config.py` | Loads the project `.env` file and defines paths, model IDs, chunk settings, and retrieval count. |
| `src/ingestion/loader.py` | Discovers and validates Markdown files and creates source metadata. |
| `src/ingestion/chunker.py` | Splits documents and adds deterministic chunk IDs and metadata. |
| `src/ingestion/embeddings.py` | Creates normalized CPU embeddings with HuggingFace. |
| `src/ingestion/vector_store.py` | Opens the persistent Chroma collection and upserts or removes source chunks. |
| `src/ingestion/index_knowledge_base.py` | Runs the complete indexing and synchronization workflow. |
| `src/retrieval/retriever.py` | Runs top-k ChromaDB similarity search. |
| `src/pipeline/prompt.py` | Defines question-contextualization and answer-generation prompts. |
| `src/pipeline/rag_chain.py` | Contextualizes, retrieves, formats context, generates the answer, and returns sources. |
| `src/ui/chat_history.py` | Converts Gradio string or structured content into bounded plain-text history. |
| `src/ui/gradio_app.py` | Initializes components and handles chat submission, source display, and clearing. |

## Knowledge base

The included fictional business documents are:

| Area | Documents |
|---|---|
| Products | `smartphones.md`, `accessories.md` |
| Policies | `return_refund_policy.md`, `shipping_policy.md` |
| Operations | `inventory_sop.md`, `customer_support_sop.md` |

Add or edit Markdown files under `data/knowledge_base/`, then run the indexing command again to synchronize ChromaDB.

## Configuration

The project targets **Python 3.13**. The language model is configured in `src/config.py` as `openai/gpt-oss-20b` served through Groq; the application calls Groq, not the OpenAI API. Embeddings are generated locally on CPU using `sentence-transformers/all-MiniLM-L6-v2`.

| Setting | Current value |
|---|---:|
| Chunk size | 800 characters |
| Chunk overlap | 150 characters |
| Retrieval count (`k`) | 4 |
| Chroma collection | `retailops_knowledge_base` |
| Gradio share link | Disabled (`share=False`) |

The package requirements are currently unpinned, so exact installed versions can vary between environments.

### API key

Copy `.env.example` to `.env` and set your own Groq API key:

```env
GROQ_API_KEY=your_groq_api_key
```

Keep the real `.env` file private. `.gitignore` excludes it, along with the local virtual environment, generated Gradio files, ChromaDB data, and Python cache files. The committed `.env.example` contains only a placeholder.

## Setup and run

From the project root:

1. Create and activate a virtual environment.

   **Windows PowerShell**

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   **macOS/Linux**

   ```bash
   python3.13 -m venv .venv
   source .venv/bin/activate
   ```

2. Install the dependencies.

   ```bash
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   ```

3. Create `.env` from the template and add your Groq API key.

   **Windows PowerShell**

   ```powershell
   Copy-Item .env.example .env
   ```

   **macOS/Linux**

   ```bash
   cp .env.example .env
   ```

4. Index the knowledge base. This downloads/initializes the embedding model as needed and writes the persistent ChromaDB collection.

   ```bash
   python -m src.ingestion.index_knowledge_base
   ```

5. Launch the Gradio app.

   ```bash
   python -m src.ui.gradio_app
   ```

Gradio prints the local URL when the app starts, typically `http://127.0.0.1:7860`. Public sharing is disabled by default. The app needs a valid Groq API key and an indexed ChromaDB collection to answer questions.

## Inspection and smoke checks

```bash
# Inspect documents and chunk metadata before indexing
python -m src.ingestion.inspect_chunks

# Inspect records in the persistent vector store
python -m src.ingestion.inspect_vector_store

# Inspect retrieval results for sample questions
python -m src.retrieval.inspect_retrieval

# Run the manual RAG smoke check (requires an indexed store and Groq API key)
python -m src.pipeline.test_rag_chain
```

`src/pipeline/test_rag_chain.py` is a manual smoke-check script, not an automated pytest test. The automated tests currently cover chat-history formatting, including Gradio 6 text blocks, legacy string content, welcome-message filtering, non-text blocks, and the 20-message bound. Run them with either command:

```bash
python -m unittest discover -s tests -v
python -m pytest tests/ -v
```

The RAG pipeline, retrieval quality, and live Groq responses do not yet have automated end-to-end coverage.

## Current limitations

- Retrieval is semantic similarity search only. MMR and reranking are not yet implemented.
- There is no labeled retrieval benchmark or end-to-end RAG evaluation suite.
- Automated tests cover chat-history formatting; ingestion and full RAG pipeline tests are still needed.
- Conversation history is kept in the active Gradio chat, bounded to the latest 20 messages; it is not persistent user memory across sessions.
- Questions are retrieved even when they are personal-memory questions; the answer prompt receives history and business context separately.
- Requirements are not pinned to exact package versions.

## Future Improvements

### Retrieval quality with MMR

Add Maximal Marginal Relevance (MMR) as an alternative retrieval strategy. MMR can balance query relevance with diversity among selected chunks, reducing redundant results. Compare it with the current similarity-search baseline on a fixed set of questions and relevance judgments. [LangChain vector-store retriever reference](https://reference.langchain.com/python/langchain-core/vectorstores/base/VectorStoreRetriever) describes the retriever interface and search options.

### Candidate reranking

Add a second-stage reranker after initial vector retrieval. Retrieve a larger candidate set efficiently, then score each query-document pair with a cross-encoder and pass only the best-ranked chunks to the answer prompt. Measure retrieval quality gains alongside added latency and compute cost. [Sentence Transformers retrieve-and-rerank guide](https://www.sbert.net/examples/sentence_transformer/applications/retrieve_rerank/README.html) describes this two-stage pattern.

### Retrieval and answer evaluation

Build a versioned evaluation set of representative RetailOps questions with relevant source chunks and reference answers. Measure retrieval ranking with **NDCG@k** so highly relevant documents near the top receive greater credit; also track metrics such as Recall@k and MRR. Compare similarity search, MMR, and reranking on the same queries. [Scikit-learn's NDCG reference](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.ndcg_score.html) defines the ranking metric.

Evaluate the generated answers separately for faithfulness to retrieved context, answer relevance/correctness, and source attribution. Keep a regression report so prompt, chunking, retrieval, or model changes can be compared against the same dataset. A framework such as [Ragas](https://docs.ragas.io/en/stable/) can help organize RAG-specific evaluations, while human review should remain part of the quality process.

### Reliability and reproducibility

- Add unit tests for loading, chunking, retrieval, and source formatting, plus mocked end-to-end pipeline tests.
- Add error handling and tests for missing credentials, model failures, empty collections, and indexing failures.
- Pin compatible dependency versions and document the supported Python version.
- Track latency and Groq usage for contextualization and answer generation.
- Consider hybrid retrieval and metadata filters if evaluation shows gaps that dense similarity alone does not address.
