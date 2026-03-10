# 🔍 Vector Search in Practice: Semantic Search with LLMs

A complete **Semantic Search** and **RAG (Retrieval-Augmented Generation)** pipeline built on the Flipkart Product Reviews Dataset.

> Built for the **NIAT Masterclass** — Vector Search in Practice: Semantic Search with LLMs

---

## 🎯 Objective

Traditional keyword-based search fails when users express their intent differently from stored text. This project builds an **intent-aware search system** that retrieves results based on *meaning*, not just keyword matching.

For example, searching for **"energy-efficient AC"** successfully finds products labeled as *"low-power air conditioner"* — something keyword search cannot do.

---

## 🛠️ Pipeline Overview

| Step | Component | Technology |
|------|-----------|------------|
| 1 | Data Preprocessing | Pandas, Regex |
| 2 | EDA & Visualization | Matplotlib, Seaborn, WordCloud, PCA |
| 3 | Embedding Generation | Sentence-Transformers (`all-MiniLM-L6-v2`) |
| 4 | Vector Indexing | FAISS (`IndexFlatIP` with cosine similarity) |
| 5 | Semantic Search | FAISS + Sentence-Transformers |
| 6 | RAG Pipeline | `google/flan-t5-base` (Seq2Seq generation) |
| 7 | Evaluation | Precision@K & Recall@K (K = 1, 3, 5, 10) |

---

## 📊 Key Features

- **Sentence Embeddings**: 384-dimensional dense vectors using `all-MiniLM-L6-v2`
- **FAISS Index**: Normalized embeddings (L2) → Inner Product search = Cosine Similarity
- **RAG Pipeline**: Retrieval-Augmented Generation with `google/flan-t5-base`
- **Evaluation**: Keyword-based ground truth on actual document text
- **EDA Visualizations**: Rating distribution, word clouds, text length analysis, PCA embedding plots

---

## 📁 Dataset

**Flipkart Product Customer Reviews Dataset**
- **Source**: [Kaggle](https://www.kaggle.com/datasets/niraliivaghani/flipkart-product-customer-reviews-dataset)
- **Size**: ~205,000+ product reviews
- **Columns**: Product Name, Product Price, Rate, Review, Summary, Sentiment

The dataset is automatically downloaded from Kaggle using `kagglehub` — no manual download needed.

---

## 🚀 Quick Start

### Run on Google Colab (Recommended)
1. Open `Semantic_Search_RAG.ipynb` in Google Colab
2. Click **Runtime → Run All**
3. The first cell installs all dependencies automatically
4. The dataset downloads automatically from Kaggle

### Run Locally
```bash
# Install dependencies
pip install faiss-cpu sentence-transformers transformers wordcloud kagglehub

# Open in Jupyter
jupyter notebook Semantic_Search_RAG.ipynb
```

---

## 📈 Results

### Semantic Search
The system successfully retrieves semantically relevant products for queries like:
- *"energy efficient air conditioner"*
- *"best budget smartphone with good camera"*
- *"comfortable running shoes for daily use"*

### RAG Pipeline
Generates coherent, context-aware answers by combining retrieved reviews with the flan-t5-base language model.

### Evaluation Metrics
Precision@K and Recall@K evaluated across 8 queries with K = 1, 3, 5, 10 using keyword-based ground truth on actual document text.

---

## 🏗️ Technical Decisions

| Decision | Rationale |
|----------|-----------|
| FAISS normalize **before** `index.add()` | Ensures inner product = cosine similarity |
| `AutoModelForSeq2SeqLM` for T5 | Proper seq2seq generation (not echo-back) |
| Keyword-based ground truth | Matches on actual document text, not sentiment |
| 10K sample for embeddings | Balances runtime (~3 min) with representation |

---

## 📜 License

This project is for educational purposes as part of the NIAT Masterclass.

---

*Built with ❤️ using Sentence-Transformers, FAISS, and Hugging Face Transformers*
