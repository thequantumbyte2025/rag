from sentence_transformers import SentenceTransformer
import chromadb

# Inicializar el modelo de embeddings
embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# Conectar con la base persistida de Chroma
chroma_client = chromadb.PersistentClient(path="./chroma_db_txt_imgs")
collection = chroma_client.get_collection("manual_contpaqi")

query = "¿Cómo cancelo un cheque?"
q_vector = embedder.encode(query).tolist()

results = collection.query(
    query_embeddings=[q_vector],
    n_results=2
)

for i in range(len(results["documents"][0])):
    meta = results["metadatas"][0][i]
    print(f"Resultado {i+1}")
    print(f"Título: {meta['titulo']} (Sección {meta['id']})")
    print(results["documents"][0][i][:300], "...\n")
    if meta["imagenes"]:
        print("Imágenes relacionadas:", meta["imagenes"], "\n")
