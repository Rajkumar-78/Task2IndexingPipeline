from pathlib import Path
import hashlib, time, uuid
import pymupdf
from docx import Document
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient, models
from config import CHUNK_SIZE, CHUNK_OVERLAP, MODEL_NAME, COLLECTION_NAME, QDRANT_PATH

DATA_DIR = Path("data/documents")
NAMESPACE = uuid.UUID("8d14d6b8-2ed2-4f35-a9a1-7fd2b80d1a20")

def timed(label, start, detail):
    print(f"[{label}] {detail} | {time.perf_counter()-start:.2f}s")

def parse_file(path):
    suffix = path.suffix.lower()
    records = []
    if suffix == ".pdf":
        doc = pymupdf.open(path)
        for i, page in enumerate(doc):
            text = page.get_text().strip()
            if text:
                records.append({"text": text, "page": i + 1, "section": " / ".join([x for x in text.splitlines()[:2] if x]) or "Document"})
    elif suffix == ".docx":
        doc = Document(path)
        current_section = "Document"
        text_lines = []
        for para in doc.paragraphs:
            line = para.text.strip()
            if not line:
                continue
            if para.style.name.startswith("Heading"):
                current_section = line
            text_lines.append(line)
        if text_lines:
            records.append({"text": "\n".join(text_lines), "page": None, "section": current_section})
    elif suffix == ".txt":
        text = path.read_text(encoding="utf-8", errors="ignore").strip()
        if text:
            records.append({"text": text, "page": None, "section": text.splitlines()[0][:100]})
    return records

def split_words(text):
    words = text.split()
    if not words:
        return []
    chunks, start = [], 0
    while start < len(words):
        end = min(start + CHUNK_SIZE, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start = end - CHUNK_OVERLAP
    return chunks

def stable_id(source, page, section, chunk_index, content):
    key = f"{source}|{page}|{section}|{chunk_index}|{hashlib.sha256(content.encode()).hexdigest()}"
    return str(uuid.uuid5(NAMESPACE, key))

def main():
    total = time.perf_counter()
    files = sorted(p for p in DATA_DIR.rglob("*") if p.is_file() and p.suffix.lower() in {".pdf",".docx",".txt"})
    print(f"[LOAD] Loaded {len(files)} documents")
    t = time.perf_counter()
    parsed = []
    for path in files:
        for rec in parse_file(path):
            rec["source"] = path.name
            parsed.append(rec)
    pages = sum(1 for x in parsed if x["page"] is not None)
    timed("PARSE", t, f"Parsed {len(parsed)} text sections/pages (PDF pages: {pages})")
    t = time.perf_counter()
    chunks = []
    for rec in parsed:
        for i, chunk in enumerate(split_words(rec["text"])):
            chunks.append({
                "id": stable_id(rec["source"], rec["page"], rec["section"], i, chunk),
                "source": rec["source"], "page": rec["page"],
                "section": rec["section"], "chunk_index": i, "text": chunk
            })
    timed("CHUNK", t, f"Created {len(chunks)} chunks (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})")
    t = time.perf_counter()
    model = SentenceTransformer(MODEL_NAME)
    vectors = model.encode([c["text"] for c in chunks], normalize_embeddings=True, show_progress_bar=False)
    timed("EMBED", t, f"Created {len(vectors)} embeddings")
    t = time.perf_counter()
    client = QdrantClient(path=QDRANT_PATH)
    if not client.collection_exists(COLLECTION_NAME):
        client.create_collection(COLLECTION_NAME, vectors_config=models.VectorParams(size=len(vectors[0]), distance=models.Distance.COSINE))
    points = [
        models.PointStruct(
            id=c["id"], vector=v.tolist(),
            payload={k: c[k] for k in ("source","page","section","chunk_index","text")}
        )
        for c, v in zip(chunks, vectors)
    ]
    if points:
        client.upsert(collection_name=COLLECTION_NAME, points=points, wait=True)
    count = client.count(collection_name=COLLECTION_NAME, exact=True).count
    timed("STORE", t, f"Upserted {len(points)} points; collection now has {count} points (stable IDs prevent duplicates)")
    client.close()
    print(f"TOTAL: {len(files)} docs -> {len(chunks)} chunks -> {len(vectors)} embeddings -> {count} stored points")
    print(f"Completed in {time.perf_counter()-total:.2f}s")

if __name__ == "__main__":
    main()

