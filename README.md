# 💻 Coursework Chatbot

A course-scoped Retrieval-Augmented Generation (RAG) chatbot for university study questions. It retrieves evidence from course PDFs, slides, notebooks, captions, and CSV data, answers in the context of a selected course, and returns source citations.

---

## 🧠 Features

The project is intended to work after a normal Python setup using the bundled evidence corpus. It includes:

- A command-line question interface
- An HTTP API with OpenAPI/Swagger documentation
- Offline retrieval and answer mode
- Optional integration with an OpenAI-compatible chat model
- Course-aware citations for pages, slides, notebook cells, CSV items, and video timestamps
- Retrieval, routing, safety, reliability, scope, and latency evaluation suites

---

## 🗂️ Project Structure

```text
.
|-- README.md
|-- Coursework_Chatbot/
|   |-- coursework_rag/       Chatbot, retrieval, indexing, API, and tutor logic
|   |-- data/                 Course manifest, source documents, captions, and golden sets
|   |-- evals/                Evaluation entry points and comparison tools
|   |-- goldens/              Named evaluator JSON datasets
|   |-- tests/                Unit and integration tests
|   |-- requirements.txt
|   `-- start_here.py         Optional dependency installer
```
---

## 🚀Getting Started

Run the commands below from the `Coursework_Chatbot` directory.

### Requirements

- Python 3.11 or newer
- `pip`
- Windows, macOS, or Linux

Python 3.13 is supported by the base installation. Some optional OCR/audio packages are limited to supported versions and platforms.

### Installation

### Windows PowerShell

```powershell
cd .\Coursework_Chatbot
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### macOS or Linux

```sh
cd Coursework_Chatbot
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The core dependencies include FastAPI, Uvicorn, NumPy, scikit-learn, PyMuPDF, Pillow, HTTPX, and Pytest.

### Quick start

Ask a question in offline mode:

```sh
python -m coursework_rag ask nlp "How does skip-gram work?" --offline
```

The first run may build or cache the selected course's retrieval index. The bundled evidence snapshot is used by default.

List the indexed courses:

```sh
python -m coursework_rag warm
```

The project includes these course IDs:

- `artificial-intelligence`
- `deep-learning`
- `machine-learning`
- `nlp`
- `speech`
- `generative-ai`
- `conversational-ai`
- `llm-evaluations`

### Routes

Use `--route` to request a specific response mode:

```sh
python -m coursework_rag ask nlp "Calculate the negative sampling loss" --route numerical --offline
python -m coursework_rag ask machine-learning "Create a quiz on k-means" --route practice --offline
python -m coursework_rag ask deep-learning "Help me debug this Keras model" --route lab --offline
```

Supported routes are `auto`, `explain`, `numerical`, `practice`, `lab`, and `search`.

### HTTP API

Start the local API:

```sh
python -m coursework_rag serve
```

Open:

- Swagger UI: <http://127.0.0.1:8000/docs>
- Health check: <http://127.0.0.1:8000/api/health>
- Course list: <http://127.0.0.1:8000/api/courses>

Example request:

```sh
curl -X POST "http://127.0.0.1:8000/api/ask" ^
  -H "Content-Type: application/json" ^
  -d "{\"course_id\":\"nlp\",\"query\":\"How does skip-gram work?\",\"route\":\"explain\"}"
```

For macOS or Linux, replace the final `^` with `\` or submit the same JSON using an API client.

Common endpoints include:

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | Check readiness and answer mode |
| `GET` | `/api/courses` | List courses and indexed topics |
| `POST` | `/api/ask` | Ask a course-scoped question |
| `GET` | `/api/courses/{course_id}/evidence/{evidence_id}` | Preview a citation |
| `GET` | `/api/courses/{course_id}/evidence/{evidence_id}/original` | Open the original source |
| `GET` | `/api/courses/{course_id}/evidence/{evidence_id}/assets/{asset_index}` | Retrieve a source image asset |

### Optional live model

The default offline mode only returns and checks bundled evidence. To use an OpenAI-compatible chat endpoint, set environment variables before starting the chatbot:

```powershell
$env:COURSEWORK_MODEL_URL = "https://your-provider.example/v1"
$env:COURSEWORK_MODEL = "your-model-id"
$env:COURSEWORK_MODEL_KEY = "your-api-key"   # if required
python -m coursework_rag ask nlp "Explain attention in my own words"
```

For a Unix shell:

```sh
export COURSEWORK_MODEL_URL="https://your-provider.example/v1"
export COURSEWORK_MODEL="your-model-id"
export COURSEWORK_MODEL_KEY="your-api-key"
python -m coursework_rag ask nlp "Explain attention in my own words"
```

`COURSEWORK_MODEL_URL` must be the API base URL ending before `/chat/completions`.

| Variable | Purpose |
| --- | --- |
| `COURSEWORK_MODEL_URL` | OpenAI-compatible API base URL |
| `COURSEWORK_MODEL` | Chat model ID |
| `COURSEWORK_MODEL_KEY` | Optional API key |
| `COURSEWORK_MODEL_VISION` | Set to `1` to enable image evidence |
| `COURSEWORK_MODEL_JSON` | Set to `0` to disable JSON response mode |
| `COURSEWORK_JUDGE_URL` | Optional separate judge API URL |
| `COURSEWORK_JUDGE_MODEL` | Judge model ID |
| `COURSEWORK_JUDGE_KEY` | Optional judge API key |
| `COURSEWORK_RERANK_MODEL` | Optional reranker model ID |
| `COURSEWORK_EMBEDDING_MODEL` | Optional embedding model ID |
| `COURSEWORK_API_TOKEN` | Require bearer authentication for API requests |
| `COURSEWORK_RUNTIME` | Override the bundled or local runtime directory |

For example, protect the API:

```sh
export COURSEWORK_API_TOKEN="change-this-token"
python -m coursework_rag serve
```

Requests can then send `Authorization: Bearer change-this-token`.

Do not commit API keys or tokens to source control.

### Optional dependencies

Use `start_here.py --install` with one or more feature flags:

```sh
python start_here.py --install --ocr
python start_here.py --install --multilingual
python start_here.py --install --neural
python start_here.py --install --audio
python start_here.py --install --office
```

- `--ocr`: OCR support for rebuilding scanned or image-heavy sources
- `--multilingual`: ONNX runtime and multilingual embedding support
- `--neural`: Sentence Transformers support and reranking
- `--audio`: Faster local Whisper transcription support
- `--office`: Windows native PowerPoint export support

Enable the optional features at runtime:

```sh
export COURSEWORK_EMBEDDING_MODEL="multilingual-e5-small-onnx"
export COURSEWORK_RERANK_MODEL="your-reranker-model-id"
```


Then pass `--slide-renders runtime/slide-renders` to the `index` command.

---

Author: Anushka Srivastava
