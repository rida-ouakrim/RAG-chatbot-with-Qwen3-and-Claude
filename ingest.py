import os
import fitz  # PyMuPDF
from langchain.text_splitter import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
import numpy as np  # Ajout pour les calculs de norme

def extract_text_from_pdfs(pdf_folder="data"):
    all_texts = []
    for filename in os.listdir(pdf_folder):
        if filename.endswith(".pdf"):
            path = os.path.join(pdf_folder, filename)
            doc = fitz.open(path)
            text = ""
            for page in doc:
                text += page.get_text()
            all_texts.append(text)
    return all_texts

def chunk_texts(texts, chunk_size=500, chunk_overlap=50):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    chunks = []
    for text in texts:
        chunks.extend(splitter.split_text(text))
    return chunks

def embed_chunks(chunks):
    print("[🔄] Téléchargement et chargement du modèle d'embeddings depuis Hugging Face...")
    print("[🔄] Modèle: all-MiniLM-L6-v2 (modèle standard)")
    
    try:
        model = SentenceTransformer("all-MiniLM-L6-v2")
        print("[✅] Modèle chargé avec succès!")
        
        print(f"[⚙️] Génération des embeddings pour {len(chunks)} chunks...")
        print("[📊] Dimension des embeddings: 384")
        
        embeddings = model.encode(chunks, show_progress_bar=True, convert_to_numpy=True)
        
        print(f"[✅] Embeddings générés avec succès!")
        print(f"[📈] Nombre d'embeddings créés: {len(embeddings)}")
        print(f"[📏] Dimension de chaque embedding: {embeddings[0].shape[0]}")
        
        # Vérification de la qualité des embeddings
        print("[🔍] Vérification de la qualité des embeddings...")
        for i, emb in enumerate(embeddings[:3]):  # Vérifier les 3 premiers
            norm = np.linalg.norm(emb)
            print(f"   Chunk {i+1}: norme = {norm:.4f} (normal si entre 0.5 et 2.0)")
        
        return embeddings
        
    except Exception as e:
        print(f"[❌] Erreur lors du chargement du modèle: {e}")
        print("[💡] Vérifiez votre connexion internet ou essayez plus tard")
        raise e

def store_in_chromadb(chunks, embeddings, persist_dir="db"):
    # Nouvelle syntaxe ChromaDB
    client = chromadb.PersistentClient(path=persist_dir)
    collection = client.get_or_create_collection(name="personal_docs")

    # Ajout dans ChromaDB
    for i, (chunk, emb) in enumerate(zip(chunks, embeddings)):
        collection.add(
            documents=[chunk],
            embeddings=[emb.tolist()],
            ids=[f"chunk_{i}"]
        )
    print(f"[✅] {len(chunks)} chunks stockés dans ChromaDB")

def ingest():
    print("[1] Extraction des PDF...")
    texts = extract_text_from_pdfs()
    print(f"[2] {len(texts)} document(s) traité(s)")

    print("[3] Découpage en chunks...")
    chunks = chunk_texts(texts)

    print(f"[4] {len(chunks)} chunks générés. Génération des embeddings...")
    embeddings = embed_chunks(chunks)

    print("[5] Stockage dans ChromaDB...")
    store_in_chromadb(chunks, embeddings)
    print("[✅] Ingestion terminée et persistée dans db/")

if __name__ == "__main__":
    ingest()
