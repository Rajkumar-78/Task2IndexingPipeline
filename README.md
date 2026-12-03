# Task 2 - RAG Indexing Pipeline

# Week 7 Day 1 - RAG

## Setup (Windows PowerShell)
```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1

py -m pip install -r requirements.txt
```

Use Python commands shown in this README from the project folder. If PowerShell blocks activation, run:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

## Pipeline
1. Load PDF, DOCX and TXT files from `data/documents`.
2. Parse text and page/section information.
3. Chunk with Week 6 settings: **512 words per chunk, 50 words overlap**.
4. Embed with local `all-MiniLM-L6-v2` (384 dimensions).
5. Upsert to local Qdrant using stable UUID5 IDs. Re-running the script updates the same points instead of duplicating them.

## Run
```powershell
py -m pip install -r requirements.txt
py build_index.py
```
The first run downloads the embedding model and may take a few minutes. Qdrant data is saved in `qdrant_storage`.
