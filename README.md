# Truth Finder

**A Multi-Stage NLP Pipeline for Transparent, Evidence-Grounded Fact Verification**

> DIVA Final Project · Rutgers University · Spring 2026

Truth Finder accepts a natural-language claim and returns a verdict — TRUE, FALSE, NOT ENOUGH INFO, or UNCERTAIN — together with a calibrated confidence score and a fully traceable set of evidence sources. Every verdict is anchored to retrieved, user-inspectable sources rather than a black-box language model.

---

## Table of Contents

1. [Screenshots](#screenshots)
2. [Prerequisites](#prerequisites)
3. [Installation](#installation)
   - [Backend](#backend-installation)
   - [Frontend](#frontend-installation)
4. [Environment Variables](#environment-variables)
5. [Dataset — FEVER 2019 Wikipedia Corpus](#dataset--fever-2019-wikipedia-corpus)
6. [Running the System](#running-the-system)
7. [Running the Evaluation](#running-the-evaluation)
8. [Project Structure](#project-structure)
9. [API Reference](#api-reference)

---

## Screenshots

**Claim Input**

![Claim input screen](Image/frontend_input.png)

**Verdict & Evidence Dashboard**

![Verdict and evidence dashboard](Image/Frontend.png)

**Interactive Evidence Visualization**

![Interactive evidence graph](Image/Interactive_viz.png)

---

## Prerequisites

| Requirement | Version | Purpose |
|---|---|---|
| Python | 3.10 or 3.11 | Backend runtime |
| Node.js | 18 or later | Frontend build tool |
| npm | 9 or later | Frontend package manager |
| Git | Any | Cloning the repository |

Verify your versions:

```bash
python --version
node --version
npm --version
```

---

## Installation

### Backend Installation

**Step 1 — Create and activate a virtual environment**

```bash
# Windows (PowerShell)
python -m venv venv
.\venv\Scripts\Activate.ps1

# macOS / Linux
python -m venv venv
source venv/bin/activate
```

**Step 2 — Install Python dependencies**

```bash
pip install -r requirements.txt
```

This installs: `fastapi`, `uvicorn`, `transformers`, `torch`, `spacy`, `scikit-learn`, `datasketch`, `networkx`, `trafilatura`, `ddgs`, `openai`, `pydantic`, `python-dotenv`, `negspacy`.

**Step 3 — Download the SpaCy English language model**

```bash
python -m spacy download en_core_web_sm
```

**Step 4 — Download the DeBERTa-v3 NLI model** (done automatically on first run)

The model `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` is downloaded from Hugging Face on the first call to `POST /verify`. Ensure you have an internet connection and approximately **900 MB** of free disk space.

---

### Frontend Installation

```bash
cd frontend
npm install
```

This installs: `react`, `react-dom`, `react-force-graph-2d`, `recharts`, `axios`, and `vite`.

---

## Environment Variables

Copy the example environment file and fill in your credentials:

```bash
cp .env.example .env
```

Edit `.env`:

```env
# Required for LLM fallback (optional — system runs without it)
OPENROUTER_API_KEY=your_openrouter_api_key_here

# LLM model used as fallback when NLI confidence is low
FACT_CHECK_LLM_MODEL=mistralai/mistral-7b-instruct
```

The system runs fully without an OpenRouter key — the LLM is only used as a last-resort fallback when DeBERTa-v3 confidence is insufficient.

---

## Dataset — FEVER 2019 Wikipedia Corpus

Truth Finder uses the Wikipedia dump from the **FEVER 2019 shared task** as its offline knowledge base (5.4 million articles across 109 JSONL shards).

**Dataset repository:**
> https://github.com/UKPLab/fever2019-interactive-evidence-detection

**Download the wiki-pages corpus:**

The pre-processed Wikipedia JSONL files used by this system can be obtained from the FEVER project:

```
https://fever.ai/dataset/fever.html
```

Direct download (wiki-pages.zip, ~7.6 GB uncompressed):

```bash
# Download
wget https://fever.ai/download/fever/wiki-pages.zip

# Unzip into the expected location
unzip wiki-pages.zip -d backend/data/
```

The extracted files should produce:

```
backend/data/wiki-pages/wiki-001.jsonl
backend/data/wiki-pages/wiki-002.jsonl
...
backend/data/wiki-pages/wiki-109.jsonl
```

> **Note:** The repository already includes all 109 shards under `backend/data/wiki-pages/`. This step is only needed if you are setting up from scratch.

---

## Running the System

Both the backend and frontend must run simultaneously in separate terminals.

### Terminal 1 — Start the Backend API

```bash
# From the project root, with the virtual environment activated
cd backend
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

The API will be available at: `http://localhost:8000`

Interactive API documentation: `http://localhost:8000/docs`

### Terminal 2 — Start the Frontend

```bash
# From the project root
cd frontend
npm run dev
```

The web interface will be available at: `http://localhost:5173`

---

## Running the Evaluation

With the backend running, open a third terminal:

```bash
# From the project root, with the virtual environment activated

# Run all 40 test claims (recommended timeout: 350 seconds per claim)
python eval/run_evaluation.py --limit 40 --timeout 350

# Run a quick subset (first 10 claims)
python eval/run_evaluation.py --limit 10 --timeout 120
```

Results are written to:

| File | Contents |
|---|---|
| `eval/results/results.csv` | Per-claim predictions vs. gold labels |
| `eval/results/errors.csv` | Wrong predictions only |
| `eval/results/metrics.json` | Accuracy, F1, confusion matrix, calibration |

---

## Project Structure

```
fact-check-explorer/
├── README.md                    ← This file
├── requirements.txt             ← Python dependencies
├── .env.example                 ← Environment variable template
├── report.tex                   ← Full technical report (LaTeX)
├── summary_page.tex             ← One-page system summary (LaTeX)
├── workflow_diagram.mmd         ← System architecture diagram (Mermaid)
│
├── backend/
│   ├── main.py                  ← FastAPI application entry point
│   ├── config.py                ← Shared constants and configuration
│   ├── schemas.py               ← Pydantic request/response models
│   ├── similarity.py            ← Jaccard, cosine, n-gram similarity
│   ├── source_ranking.py        ← PageRank-based authority scoring
│   ├── spacy_nlp.py             ← SpaCy NLP utilities
│   ├── services/
│   │   └── fact_checker.py      ← Core 6-stage verification pipeline
│   └── data/
│       └── wiki-pages/          ← FEVER 2019 Wikipedia corpus (109 shards)
│
├── frontend/
│   ├── package.json
│   ├── vite.config.js
│   └── src/
│       ├── App.jsx              ← Main application component
│       ├── ConfidenceGauge.jsx  ← Animated verdict confidence arc
│       ├── EvidenceGraph.jsx    ← Force-directed evidence network
│       ├── SourceRadar.jsx      ← Per-source score radar chart
│       └── DomainBreakdown.jsx  ← Evidence domain bar chart
│
└── eval/
    ├── test_claims.json         ← 40-claim labelled evaluation set
    ├── run_evaluation.py        ← Automated evaluation script
    └── results/
        ├── results.csv
        ├── errors.csv
        └── metrics.json
```

---

## API Reference

### `GET /`
Health check. Returns system status.

### `GET /domains`
Returns the list of supported claim domains.

```json
["general", "science", "history", "health", "finance", "law", "sports", "politics"]
```

### `POST /verify`
Standard fact-check endpoint.

**Request body:**
```json
{
  "claim": "The Eiffel Tower is located in Paris."
}
```

**Response:**
```json
{
  "verdict": "TRUE",
  "confidence": 0.87,
  "evidence": [...],
  "domain": "general",
  "processing_time": 42.3
}
```

### `POST /deep-dive`
Extended analysis with cross-source synthesis and additional evidence nodes.

**Request body:** same as `/verify`

**Response:** same schema with additional `synthesis` and `graph` fields.

---

## Quick Command Reference

```bash
# Activate virtual environment (Windows)
.\venv\Scripts\Activate.ps1

# Start backend
cd backend && uvicorn main:app --reload

# Start frontend
cd frontend && npm run dev

# Run full evaluation
python eval/run_evaluation.py --limit 40 --timeout 350

# Download SpaCy model (first-time setup only)
python -m spacy download en_core_web_sm

# Install all Python dependencies
pip install -r requirements.txt

# Install all frontend dependencies
cd frontend && npm install
```
