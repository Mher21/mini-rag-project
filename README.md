# Notebooks

Experiments and prototypes for the RAG (Retrieval-Augmented Generation) project.

## Project Overview

This project implements a RAG system that:
- Loads documents from a local corpus (JSON files from [open_ragbench dataset](https://huggingface.co/datasets/vectara/open_ragbench))
- Chunks documents into smaller pieces
- Generates embeddings using sentence-transformers
- Builds and manages FAISS vector indices for fast similarity search
- Retrieves relevant chunks based on user queries
- Generates answers using the DeepSeek LLM via OpenRouter API

## Usage

Use this directory for experiments, analysis, and prototyping RAG components.