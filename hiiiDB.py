import os
from pinecone import Pinecone,ServerlessSpec
from sentence_transformers import SentenceTransformer
from huggingface_hub import login
from pypdf import PdfReader
from dotenv import load_dotenv

load_dotenv()

HF_TOKEN = os.environ.get('HUGGINGFACE_API')

pc = Pinecone(api_key=os.environ.get('PINECONE_API'))

INDEX_NAME ='resume'

login(token=HF_TOKEN)
model = SentenceTransformer("BAAI/bge-base-en-v1.5")

existing_indexes = [i.name for i in pc.list_indexes()]
if INDEX_NAME not in existing_indexes:
    pc.create_index(
        name=INDEX_NAME,
        dimension=768,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1")
    )

    
index=pc.Index(INDEX_NAME)


from pypdf import PdfReader
def load_pdf(path):
    reader = PdfReader(path)
    pages=[]
    for i,page in enumerate(reader.pages):
        text=page.extract_text()
        if text.strip():
            pages.append({"page": i + 1, "text": text})
    return pages 




def chunk_text(text, chunk_size=500, overlap=50):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i : i + chunk_size])
        chunks.append(chunk)
    return chunks


def embed_and_upsert(pages, source_name="document"):
    vectors = []
    for page in pages:
        chunks = chunk_text(page["text"])
        for j, chunk in enumerate(chunks):
            embedding = model.encode(chunk).tolist()
            vector_id = f"{source_name}-page{page['page']}-chunk{j}"
            vectors.append({
                "id": vector_id,
                "values": embedding,
                "metadata": {
                    "text": chunk,
                    "page": page["page"],
                    "source": source_name
                }
            })

    # upsert in batches of 10066
    batch_size = 100
    for i in range(0, len(vectors), batch_size):
        index.upsert(vectors=vectors[i : i + batch_size])

    print(f"✅ Upserted {len(vectors)} chunks to Pinecone")


def my_retriever(query, top_k=3):
    print("calling my retriver")
    query_embedding = model.encode(query).tolist()
    print("\n\nq")
    results = index.query(
        vector=query_embedding,
        top_k=top_k,
        include_metadata=True
    )
    print("\n\nres")
    print(results)
    return results.matches
    




