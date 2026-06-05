import os
import re
import pickle
import numpy as np
import faiss
from pypdf import PdfReader
from openai import OpenAI

# -----------------------
# Init
# -----------------------
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# -----------------------
# 1. Load PDF
# -----------------------
def load_pdf(path):
    reader = PdfReader(path)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
    return text

# -----------------------
# 2. Clean Text
# -----------------------
def clean_text(text):
    text = re.sub(r'\n+', '\n', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

# -----------------------
# 3. Smart Chunking
# -----------------------
def smart_chunk(text, chunk_size=500):
    sentences = re.split(r'(?<=[.!?]) +', text)
    chunks, current = [], ""

    for s in sentences:
        if len(current) + len(s) < chunk_size:
            current += " " + s
        else:
            chunks.append(current.strip())
            current = s

    if current:
        chunks.append(current.strip())

    return [c for c in chunks if len(c) > 30]

# -----------------------
# 4. Embeddings
# -----------------------
def get_embeddings(texts):
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=texts
    )
    return [e.embedding for e in response.data]

# -----------------------
# 5. Build / Load Index
# -----------------------
def build_or_load_index(chunks, filename="store.pkl"):
    if os.path.exists(filename):
        print("Loading saved embeddings...")
        with open(filename, "rb") as f:
            chunks, vectors = pickle.load(f)
    else:
        print("Creating embeddings...")
        embeddings = get_embeddings(chunks)
        vectors = np.array(embeddings).astype("float32")

        with open(filename, "wb") as f:
            pickle.dump((chunks, vectors), f)

    dim = vectors.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(vectors)

    return index, chunks

# -----------------------
# 6. Retrieval
# -----------------------
def retrieve(query, index, chunks, k=5):
    query_vec = np.array([get_embeddings([query])[0]]).astype("float32")
    distances, indices = index.search(query_vec, k)

    results = [chunks[i] for i in indices[0]]

    # DEBUG
    print("\n--- RETRIEVED CHUNKS ---")
    for i, r in enumerate(results):
        print(f"[{i}] {r[:200]}\n")

    return results

# -----------------------
# 7. Ask LLM
# -----------------------
def ask(query, index, chunks):
    context = retrieve(query, index, chunks)
    context_text = "\n\n".join(context)

    prompt = f"""
You are a strict assistant.

Rules:
- Answer ONLY from context
- If not found, say: "Not found in document"
- Do NOT guess

Context:
{context_text}

Question:
{query}
"""

    response = client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0
    )

    return response.choices[0].message.content

# -----------------------
# 8. Main
# -----------------------
if __name__ == "__main__":
    pdf_path = "/Users/ujjwalkumarupadhyay/Downloads/PrivatizationRailways_2k18_EC_184.pdf"

    print("Loading PDF...")
    raw_text = load_pdf(pdf_path)

    print("\n--- RAW TEXT SAMPLE ---\n")
    print(raw_text[:1000])

    text = clean_text(raw_text)

    print("\nChunking...")
    chunks = smart_chunk(text)

    print(f"Total chunks: {len(chunks)}")

    print("\nBuilding index...")
    index, chunks = build_or_load_index(chunks)

    print("\nReady! Ask questions (type 'exit' to quit)\n")

    while True:
        query = input("You: ")
        if query.lower() == "exit":
            break

        answer = ask(query, index, chunks)
        print("Bot:", answer)