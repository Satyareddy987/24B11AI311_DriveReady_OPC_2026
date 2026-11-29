# Fresh Mart AI — Day 5

A supermarket document assistant using Retrieval-Augmented Generation (RAG) and thread-specific conversation memory. Adapted from the AutoMate Day 5 learning exercise.

## Features

- Groq model: `openai/gpt-oss-20b`.
- PDF loading with PyPDFLoader, text chunks of 800 characters with 100 overlap.
- Local Hugging Face embeddings (`sentence-transformers/all-MiniLM-L6-v2`) on CPU.
- Chroma vector store, top 3 matches, relevance threshold 0.30 (heuristic, not a guarantee).
- LangChain agent with `search_supermarket_knowledge` retrieval tool.
- Source filename and human-readable, one-based PDF page citations.
- LangGraph InMemorySaver for separate conversation threads.
- Interactive chat and 10 manual behavioral tests.

## Files

- `task.py`: complete program.
- `test.csv`: questions and expected behavior (manual evaluation, not automatically executed).
- `README.md`: this guide.

## Run on Google Colab

1. Open https://colab.research.google.com/ and create a notebook.
2. Install dependencies in a code cell:

```python
%pip install -U langchain langchain-groq langchain-chroma langchain-huggingface langchain-community langchain-text-splitters langgraph sentence-transformers pypdf
```

3. Open Colab Secrets (key icon), add `GROQ_API_KEY` with your own key and enable notebook access. Never paste your key into public code.
4. Upload `task.py` through the Colab Files sidebar.
5. Run:

```python
%run /content/task.py
```

6. When prompted, upload one or more approved, text-based supermarket PDF documents. Examples: return/refund policy, delivery charges, food quality checklist, store FAQ, loyalty policy. Scanned PDFs without extractable text are not supported. No policy PDF is bundled; use your own approved documents or clearly labelled fictional test policies.
7. The script embeds the documents and demonstrates memory with two staff thread IDs. Enter a new thread ID to start chatting. Type `switch` to choose another ID or `exit` to stop.

## Architecture

PDFs -> pages -> text chunks -> Hugging Face embeddings -> Chroma -> retrieval tool -> LangChain/Groq agent -> grounded answer with citations.

InMemorySaver maintains chat context by thread ID. All threads share the same document index.

## Testing

Open `test.csv`, ask each question and compare the actual response with the expected behavior. For case 7, reuse the thread from case 1. For case 8, first mention a product in the original thread, then type `switch` and choose a fresh ID. Ask the new thread which product was mentioned earlier. Record PASS/REVIEW manually. Policy-dependent tests require PDFs containing the relevant policies; otherwise the correct response is that evidence is unavailable. Verify cited pages against the original PDF.

## Limitations and privacy

- Only uploaded documents are the knowledge source. No current inventory, prices, payments, messaging or Google Sheets tools from Day 4 are connected.
- Retrieval can miss relevant information; the threshold and model behavior must be evaluated. Do not treat answers as guaranteed accurate.
- Chroma uses a fresh collection per run to avoid mixing old uploads. Local database files may remain in the runtime. InMemorySaver is lost when the Python process ends. Thread IDs separate context but are not access controls; anyone with runtime access may access session data. Retrieved excerpts and chat messages are sent to the model provider. Do not upload private customer records. Delete local files/database or reset the runtime when finished.
- If the model ID is unavailable, choose a supported Groq tool-calling model. If imports fail after installation, restart the runtime and rerun the cells.
- Python syntax and CSV format checked; live API and PDF retrieval were not tested here.
