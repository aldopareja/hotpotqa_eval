## HotpotQA RAG Demo

A minimal HotpotQA evaluator using retrieval-augmented generation over a pre-embedded Wikipedia corpus. It supports two inference methods: an agentic tool-using loop and a naive single-shot retrieval.

### How it works
- **Retrieval (`tools.py`)**: `WikiDataIndex` loads `vector_database_wikipedia_articles_embedded.csv` with Polars, decodes stored embedding vectors, and keeps a NumPy matrix for fast cosine similarity. Query embeddings are computed with `text-embedding-ada-002`. Top-k chunks are concatenated as context.
- **LLM loop (`llm.py`)**: Calls an OpenAI-compatible Responses API at `http://localhost:8000/v1` that supports tool-calling. It streams tool calls and final messages, executing `wiki_data_tool` when requested by the model.
- **Evaluation (`evaluation.py`)**: Exact Match (EM), F1, precision, and recall computed with HotpotQA-compatible normalization.
- **Entry point (`hotpot_rag.py`)**: Typer CLI to run evaluation over the HotpotQA validation split with concurrency.

### Prerequisites
- Python 3.12+
- `uv` installed
- `OPENAI_API_KEY` set (for embeddings)
- OpenAI-compatible Responses server with tools at `http://localhost:8000/v1`
- `vector_database_wikipedia_articles_embedded.csv` present in the project root

### Setup (uv)
```bash
uv venv
uv sync
```

Download the pre-embedded Wikipedia corpus (if missing):
```bash
wget https://cdn.openai.com/API/examples/data/vector_database_wikipedia_articles_embedded.zip
unzip vector_database_wikipedia_articles_embedded.zip
```

Export your API key:
```bash
export OPENAI_API_KEY=your_key
```

Ensure you have an OpenAI-compatible Responses server running at `http://localhost:8000/v1` with tool-calling enabled.

### Usage
Run evaluation with the CLI:
```bash
uv run python hotpot_rag.py run \
  --num-questions 100 \
  --concurrency-limit 50 \
  --method agentic \
  --reasoning-effort medium
```

Options:
- `--num-questions/-n`: number of validation questions to evaluate (capped by dataset size)
- `--concurrency-limit/-c`: maximum concurrent questions (default 200)
- `--method/-m`: `agentic` or `naive`
- `--reasoning-effort/--effort/-e`: `low`, `medium`, or `high`

Methods:
- **agentic**: the model uses `wiki_data_tool` to retrieve context iteratively (e.g., varying `k`), then produces the final answer.
- **naive**: retrieves once with `k=10`, includes the context in a single prompt, and produces the answer without tool calls.

Output: prints average F1 and EM over the evaluated subset.

### File map
- `hotpot_rag.py`: Typer CLI and evaluation loop
- `tools.py`: Wikipedia vector index and `wiki_data_tool`
- `llm.py`: Responses API interaction and tool-calling loop
- `evaluation.py`: EM/F1/precision/recall metrics
- `pyproject.toml`: dependencies and Python version

### Quick start
```bash
uv venv && uv sync
export OPENAI_API_KEY=...
unzip vector_database_wikipedia_articles_embedded.zip  # if needed
# Ensure your Responses server is running at http://localhost:8000/v1
uv run python hotpot_rag.py run -n 100 -c 50 -m agentic -e medium
```
