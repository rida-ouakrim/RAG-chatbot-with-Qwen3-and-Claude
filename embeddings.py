# embeddings.py

from sentence_transformers import SentenceTransformer

def load_embedding_model():
    print("[📥] Chargement du modèle d'embeddings...")
    return SentenceTransformer("all-MiniLM-L6-v2")
