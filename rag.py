import os, json, re
import fitz                      # PyMuPDF, reads PDFs
import numpy as np
from sentence_transformers import SentenceTransformer
from google import genai
from google.genai import types
from dotenv import load_dotenv
load_dotenv()

embedder = SentenceTransformer("BAAI/bge-small-en-v1.5")   # local, free
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")     # check AI Studio for the current model name
THRESHOLD = 0.5                  # tune this later

def load_pdf(path):
    """Return a list of (page_number, text)."""
    doc = fitz.open(path)
    return [(i + 1, page.get_text()) for i, page in enumerate(doc)]

def chunk_pages(pages, size=300, overlap=50):
    """Split each page into ~300-word pieces (~400 tokens) with overlap."""
    chunks = []
    for page_num, text in pages:
        words = text.split()
        for start in range(0, max(len(words), 1), size - overlap):
            piece = " ".join(words[start:start + size])
            if piece.strip():
                chunks.append({"page": page_num, "text": piece})
    return chunks

def build_index(chunks):
    texts = [c["text"] for c in chunks]
    return embedder.encode(texts, normalize_embeddings=True)

def retrieve(question, chunks, vectors, k=4):
    q = embedder.encode([question], normalize_embeddings=True)[0]
    scores = vectors @ q                       # similarity to every chunk
    best = np.argsort(-scores)[:k]
    return [(chunks[i], float(scores[i])) for i in best]

def norm(s):
    return re.sub(r"\s+", " ", s).strip().lower()

NOT_FOUND = {"answer": "Not found in document.", "quote": "", "page": None, "sources": []}

def answer(question, chunks, vectors):
    hits = retrieve(question, chunks, vectors)
    if hits[0][1] < THRESHOLD:                 # nothing close enough: skip Gemini
        return NOT_FOUND

    context = "\n\n".join(f"[Page {c['page']}]\n{c['text']}" for c, _ in hits)
    prompt = f"""Answer the question using ONLY the context below.
If the answer is not in the context, set "answer" to "Not found in document."
Write the answer as a clear, complete paragraph of 3-5 sentences that explains
the details (numbers, conditions, exceptions) found in the context. Do not add
anything that is not in the context.
Return JSON: {{"answer": "...", "quote": "exact sentence copied from the context", "page": <number>}}

CONTEXT:
{context}

QUESTION: {question}"""

    resp = client.models.generate_content(
        model=MODEL, contents=prompt,
        config=types.GenerateContentConfig(temperature=0,
                                           response_mime_type="application/json"))
    try:
        data = json.loads(resp.text)
    except Exception:
        return NOT_FOUND

    if isinstance(data, list):                 # Gemini sometimes wraps it in a list
        data = data[0] if data else {}
    if not isinstance(data, dict):
        return NOT_FOUND

    if str(data.get("answer") or "").startswith("Not found"):
        return NOT_FOUND
    # Safety check: the quote must really exist in the retrieved text
    if not norm(data.get("quote", "")) or norm(data["quote"]) not in norm(context):
        return NOT_FOUND

    data["sources"] = [{"page": c["page"], "text": c["text"]} for c, _ in hits]
    return data