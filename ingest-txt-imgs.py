from sentence_transformers import SentenceTransformer
import chromadb
import json

# Función auxiliar para recuperar las imágenes desde los metadatos
def get_images_from_metadata(metadata):
    """
    Función para recuperar la lista de imágenes desde los metadatos JSON
    """
    try:
        return json.loads(metadata.get("imagenes", "[]"))
    except (json.JSONDecodeError, TypeError):
        return []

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

print(f"🔍 Consulta: '{query}'\n")
print("=" * 60)

for i in range(len(results["documents"][0])):
    meta = results["metadatas"][0][i]
    doc = results["documents"][0][i]
    
    # Recuperar las imágenes usando la función auxiliar
    imagenes = get_images_from_metadata(meta)
    
    print(f"\n📄 Resultado {i+1}")
    print(f"📋 Título: {meta['titulo']} (Sección {meta['id']})")
    print(f"📊 Nivel: {meta['nivel']}")
    print(f"🖼️  Número de imágenes: {meta.get('num_imagenes', 0)}")
    
    # Mostrar contenido del documento
    print(f"\n📝 Contenido:")
    if len(doc) > 300:
        print(doc[:300] + "...")
    else:
        print(doc)
    
    # Mostrar imágenes relacionadas si las hay
    if imagenes:
        print(f"\n🖼️  Imágenes relacionadas:")
        for idx, img_path in enumerate(imagenes, 1):
            print(f"   {idx}. {img_path}")
    else:
        print(f"\n🚫 Sin imágenes asociadas")
    
    print("\n" + "-" * 60)

print(f"\n✅ Consulta completada. Se encontraron {len(results['documents'][0])} resultados.")