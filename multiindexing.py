from pymilvus import connections, FieldSchema, CollectionSchema, DataType, Collection, utility
from sentence_transformers import SentenceTransformer

connections.connect("default", host="localhost", port="19530")
collection_name = "text_vectors_switch_index"

fields = [
    FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=False),
    FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=500),
    FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=384)
]
schema = CollectionSchema(fields, description="Switch index demo")
collection = Collection(name=collection_name, schema=schema)

model = SentenceTransformer("all-MiniLM-L6-v2")   # 384-dim embeddings
sentences = [
    "Milvus is a vector database.",
    "FAISS provides efficient similarity search.",
    "Multi-indexing can improve retrieval flexibility.",
    "Vector search is important for RAG pipelines."
]
embeddings = model.encode(sentences).tolist()
ids = list(range(len(sentences)))

collection.insert([ids, sentences, embeddings])
collection.flush()

query_emb = model.encode(["What database uses FAISS internally?"]).tolist()

# Helper to search and print
def run_search(search_params, label):
    collection.load()
    results = collection.search(
        data=query_emb,
        anns_field="embedding",
        param=search_params,
        limit=2,
        output_fields=["text"]
    )
    print(f"\n=== {label} ===")
    for hit in results[0]:
        print(f"{label} -> score={hit.distance:.4f}, id={hit.id}, text={hit.entity.get('text')}")
    collection.release()

ivf_params = {
    "index_type": "IVF_FLAT",
    "metric_type": "COSINE",
    "params": {"nlist": 64}
}
collection.create_index(field_name="embedding", index_params=ivf_params)
run_search({"nprobe": 8, "metric_type": "COSINE"}, "IVF_FLAT")

# ----------------------------

collection.drop_index()   

hnsw_params = {
    "index_type": "HNSW",
    "metric_type": "COSINE",
    "params": {"M": 16, "efConstruction": 200}
}
collection.create_index(field_name="embedding", index_params=hnsw_params)
run_search({"ef": 64, "metric_type": "COSINE"}, "HNSW")



import asyncio
from pymilvus import connections, Collection
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from functools import partial

connections.connect("default", host="localhost", port="19530")
collection = Collection("text_vectors_switch_index")
collection.load()

# Fetch all embeddings
results = collection.query(expr="id >= 0", output_fields=["embedding"])
xb = np.array([r["embedding"] for r in results], dtype='float32')
print("Number of embeddings:", xb.shape[0], "Dimension:", xb.shape[1])

dim = xb.shape[1]

index_flat = faiss.IndexFlatL2(dim)
index_flat.add(xb)
print("IndexFlatL2 contains vectors:", index_flat.ntotal)


nlist = min(1, xb.shape[0]) 
quantizer = faiss.IndexFlatL2(dim)
index_ivf = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_L2)
if xb.shape[0] >= nlist:
    index_ivf.train(xb)
    index_ivf.add(xb)
    index_ivf.nprobe = min(5, nlist)
print("IndexIVFFlat contains vectors:", index_ivf.ntotal)
M = 32
index_hnsw = faiss.IndexHNSWFlat(dim, M)
index_hnsw.hnsw.efConstruction = 2
index_hnsw.hnsw.efSearch = 1
index_hnsw.add(xb)
print("IndexHNSWFlat contains vectors:", index_hnsw.ntotal)

model = SentenceTransformer("all-MiniLM-L6-v2")
query_text = ["What database uses FAISS internally?"]
xq = model.encode(query_text).astype('float32')

k = 3 


async def async_search(index, xq, k, label):
    loop = asyncio.get_running_loop()
    
    D, I = await loop.run_in_executor(None, partial(index.search, xq, k))
    print(f"\n=== {label} ===")
    for idx, dist in zip(I[0], D[0]):
        print(f"id={idx}, distance={dist:.4f}")
    return I, D


async def main():
    tasks = [
        async_search(index_flat, xq, k, "Exact Flat"),
        async_search(index_ivf, xq, k, "IVF"),
        async_search(index_hnsw, xq, k, "HNSW"),
    ]
    await asyncio.gather(*tasks)

# Execute
asyncio.run(main())
