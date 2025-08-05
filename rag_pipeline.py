# rag_pipeline.py

import chromadb
from embeddings import load_embedding_model
from typing import List
from llm_wrapper import generate_answer

def semantic_search(query: str, top_k: int = 5, persist_dir: str = "db") -> List[str]:
    print("[🔍] Recherche sémantique lancée...")

    model = load_embedding_model()
    query_embedding = model.encode(query)

    client = chromadb.PersistentClient(path=persist_dir)
    collection = client.get_or_create_collection(name="personal_docs")

    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=top_k
    )

    documents = results["documents"][0]
    distances = results["distances"][0]

    print(f"[✅] {top_k} documents récupérés.")
    for i, doc in enumerate(documents):
        print(f"   - Résultat {i+1} (distance={distances[i]:.4f}): {doc[:100]}...")

    return documents

# rag_pipeline.py (à la suite des autres fonctions)

def rag_answer(user_question: str, llm: str = "local") -> str:
    """
    Processus complet RAG : récupère les documents pertinents et génère une réponse.
    Choix du LLM : 'local' (Ollama) ou 'claude' (API Claude).
    """
    print("[🔁] Pipeline RAG en cours...")

    # Étape 1 : Recherche sémantique
    relevant_docs = semantic_search(user_question)

    # Étape 2 : Concaténer le contexte
    context = "\n\n".join(relevant_docs)

    # Étape 3 : Générer la réponse avec le modèle choisi
    if llm == "claude":
        from llm_wrapper import generate_answer_claude
        answer = generate_answer_claude(prompt=user_question, context=context)
    else:
        from llm_wrapper import generate_answer
        answer = generate_answer(prompt=user_question, context=context)

    return answer
