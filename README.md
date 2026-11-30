# Multilingual Movie Review Translation & Sentiment Analysis

A natural language processing (NLP) project that translates French and Spanish movie/TV series synopses and reviews into English and performs sentiment analysis across a unified 30-item dataset using pre-trained Hugging Face Transformer models.

## Overview

The pipeline in `project.ipynb` processes 30 movie and TV series entries (10 each in English, French, and Spanish) through three main stages:

1. **Data Preprocessing** (`preprocess_data`):
   - Loads `data/movie_reviews_eng.csv`, `data/movie_reviews_fr.csv`, and `data/movie_reviews_sp.csv`.
   - Aligns localized column names (`Movie / TV Series` / `Titre` / `Título` → `Title`, `Year` / `Année` / `Año`, `Synopsis` / `Sinopsis`, `Review` / `Critiques` / `Críticas`).
   - Tags each record with its `Original_Language` (`English`, `French`, or `Spanish`) and concatenates all records into a single DataFrame.

2. **Neural Machine Translation** (`MarianMTModel` & `MarianTokenizer`):
   - Translates French `Synopsis` and `Review` entries into English using [`Helsinki-NLP/opus-mt-fr-en`](https://huggingface.co/Helsinki-NLP/opus-mt-fr-en).
   - Translates Spanish `Synopsis` and `Review` entries into English using [`Helsinki-NLP/opus-mt-es-en`](https://huggingface.co/Helsinki-NLP/opus-mt-es-en).

3. **Sentiment Analysis** (Hugging Face `pipeline`):
   - Classifies each English/translated `Review` as `POSITIVE` or `NEGATIVE` using [`distilbert/distilbert-base-uncased-finetuned-sst-2-english`](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english).
   - Saves the final 30-row dataset to `result/reviews_with_sentiment.csv`.

## Project Structure

```text
.
├── data/
│   ├── movie_reviews_eng.csv       # 10 English movies and reviews
│   ├── movie_reviews_fr.csv        # 10 French movies and reviews
│   └── movie_reviews_sp.csv        # 10 Spanish movies/series and reviews
├── result/
│   └── reviews_with_sentiment.csv  # Unified, translated dataset with sentiment labels
├── .gitignore
├── project.ipynb                   # Main Jupyter notebook pipeline
├── README.md
└── requirements.txt                # Python dependencies
```

## Getting Started

### Prerequisites

- Python 3.10+ (developed with Python 3.13.14)
- Internet access on first run to download pre-trained Hugging Face models and tokenizers

### Installation

1. Create and activate a virtual environment:

   ```bash
   python -m venv venv
   ```

   - **Windows (PowerShell):**
     ```powershell
     .\venv\Scripts\Activate.ps1
     ```
   - **macOS / Linux:**
     ```bash
     source venv/bin/activate
     ```

2. Install the required packages:

   ```bash
   pip install -r requirements.txt
   ```

   *(Optional)* Install `sacremoses` if you want to suppress the Marian tokenizer recommendation warning:

   ```bash
   pip install sacremoses
   ```

### Usage

1. Launch Jupyter Notebook or JupyterLab (or open `project.ipynb` in VS Code):

   ```bash
   jupyter notebook project.ipynb
   ```

2. Run all cells in `project.ipynb` sequentially.
3. Inspect the generated output in `result/reviews_with_sentiment.csv`.

## Output Schema

The exported CSV (`result/reviews_with_sentiment.csv`) contains 30 rows with the following columns:

| Column | Description |
| :--- | :--- |
| `Title` | Movie or TV series title |
| `Year` | Release year or broadcast span |
| `Synopsis` | Plot synopsis (translated to English for French and Spanish entries) |
| `Review` | Viewer review (translated to English for French and Spanish entries) |
| `Original_Language` | Source language before translation (`English`, `French`, or `Spanish`) |
| `Sentiment` | Predicted review sentiment (`POSITIVE` or `NEGATIVE`) |

## Dependencies

Key libraries listed in `requirements.txt`:

- `transformers`, `torch`, `sentencepiece` — Pre-trained translation and sentiment classification models
- `pandas`, `numpy` — Tabular data loading and manipulation
- `jupyter` — Interactive notebook environment
- `matplotlib`, `nltk`, `scikit-learn` — Additional data science and NLP utilities
