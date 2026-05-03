# 🏗️ BIS Standards Recommendation Engine
An AI‑powered Recommendation Engine using RAG (Retrieval Augmented Generation) 
to help Indian Micro and Small Enterprises (MSEs) identify relevant BIS standards 
for their building material products in seconds.

## 🎯 Problem Statement
Indian MSEs spend weeks manually identifying which BIS standards apply to their 
products. This tool automates the process using semantic search and intelligent 
retrieval.

## 🏗️ Architecture
1. **PDF Parser** (`src/parser.py`) – extracts BIS standards from SP‑21 documents.  
2. **Chunker** (`src/chunker.py`) – creates enriched chunks with metadata.  
3. **Embedder** (`src/embedder.py`) – builds Sentence‑Transformer embeddings and a FAISS index.  
4. **RAG Pipeline** (`src/rag_pipeline.py`) – processes queries, retrieves top‑k standards, and returns a brief rationale.  

## 🚀 How to Run
```bash
# Install dependencies
pip install -r requirements.txt

# Setup pipeline (PDF parsing, chunking, embeddings)
python setup.py

# Run inference on public test set
python inference.py --input public_test_set.json --output results/output.json

# Evaluate results
python eval_script.py --predictions results/output.json --ground_truth public_test_set.json