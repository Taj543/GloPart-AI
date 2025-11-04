# GloPart-AI 🌍

[![Python package](https://github.com/niravrobasak32/GloPart-AI/actions/workflows/python-app.yml/badge.svg)](https://github.com/niravrobasak32/GloPart-AI/actions)

GloPart-AI is an intelligent partner recommender for Sustainable Development projects (SDG 17 - Partnerships), using TF-IDF, cosine similarity, and fairness-aware ranking to suggest diverse collaborations.

## Key Features
- Small local dataset of partner projects (`data/projects.csv`)
- Text preprocessing (cleaning, tokenization, optional lemmatization via NLTK)
- TF-IDF vectorization with unigrams + bigrams
- Cosine similarity ranking with a simple fairness/diversity rule
- Explainability: shared keywords shown per recommendation
- Streamlit UI for interactive exploration

Quickstart
1. Create a Python 3.9+ venv and activate it.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the app from the project root:

```bash
streamlit run main.py
```

Notes
- On first run, NLTK may try to download small corpora (stopwords, wordnet). If you are offline, the code falls back to a minimal stopword list but lemmatization may not work.
- The prototype attempts to use spaCy (`en_core_web_sm`) for improved tokenization, lemmatization, and named-entity extraction. If spaCy or the model is not available the code will gracefully fall back to the NLTK-based pipeline.
- The dataset is intentionally small and designed for demonstration and teaching. Extend `data/projects.csv` with additional partners and richer descriptions for better results.

Ethics and fairness
- The prototype contains a simple per-country cap to encourage geographic diversity in results. This is a pedagogical mechanism and not a full fairness solution.

Files
- `data/projects.csv` — sample dataset (now includes Contact, Website, Capacity_Areas)
- `model_utils.py` — preprocessing, TF-IDF, similarity, explanations (uses spaCy when available)
- `main.py` — Streamlit app (Plotly charts, richer partner info)
- `tests/test_model_utils.py` — basic pytest tests for core functions
- `.github/workflows/python-app.yml` — CI workflow (runs tests on push/PR)
- `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `CHANGELOG.md`, `LICENSE` — repository governance and licensing

## Diversity and Fairness Options

The system supports multiple diversity approaches:

1. MMR (Maximal Marginal Relevance)
   - Balances relevance and diversity with tunable weights
   - `lambda`: Controls relevance (1.0) vs diversity (0.0)
   - `country_penalty_weight`: Reduces multiple selections from same country
   - `sector_penalty_weight`: Encourages sector diversity

2. Country Cap
   - Simple approach limiting partners per country
   - Set maximum partners per country (1-5)

## Setup and Installation

1. Clone the repository:
```bash
git clone https://github.com/niravrobasak32/GloPart-AI.git
cd GloPart-AI
```

2. Create a Python virtual environment (3.9+):
```bash
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. (Optional) Install spaCy model for better preprocessing:
```bash
python -m spacy download en_core_web_sm
```

## Usage

Run the Streamlit app:
```bash
streamlit run main.py
```

## Development

Run tests:
```bash
PYTHONPATH=. pytest
```

## Continuous Integration
- A GitHub Actions workflow is included (`.github/workflows/python-app.yml`) which runs pytest on Python 3.9-3.11 for pushes and pull requests to `main`.

License
Educational prototype — adapt for research and learning.
