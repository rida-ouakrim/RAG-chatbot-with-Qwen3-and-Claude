# RAG Chatbot avec Qwen3 et Claude

Un chatbot RAG (Retrieval-Augmented Generation) qui utilise soit Qwen3 (modèle local via Ollama) soit Claude (API Anthropic) pour générer des réponses basées sur des documents personnalisés.

## �� Fonctionnalités

- **Recherche sémantique** : Utilise ChromaDB pour trouver les documents les plus pertinents
- **Choix de LLM** : Interface pour choisir entre Qwen3 (local) et Claude (API)
- **Interface Streamlit** : Interface web intuitive et moderne
- **Traitement de PDF** : Extraction et traitement automatique des documents PDF

## 📋 Prérequis

- Python 3.8+
- Ollama installé avec le modèle Qwen3
- Clé API Claude (Anthropic)

## 🛠️ Installation

1. **Cloner le repository**
   ```bash
   git clone <url-du-repo>
   cd rag_chatbot
   ```

2. **Installer les dépendances**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configurer les variables d'environnement**
   ```bash
   cp .env.example .env
   # Éditer .env et ajouter votre clé API Claude
   ```

4. **Installer et configurer Ollama**
   ```bash
   # Installer Ollama (voir https://ollama.ai)
   ollama pull qwen2.5:4b
   ```

5. **Ingérer vos documents**
   ```bash
   python ingest.py
   ```

## �� Utilisation

### Lancer l'application Streamlit
```bash
streamlit run app.py
```

### Utilisation
1. Ouvrir l'application dans votre navigateur
2. Choisir le LLM (Qwen3 local ou Claude API)
3. Poser votre question
4. Obtenir une réponse basée sur vos documents

## 📁 Structure du projet
rag_chatbot/
├── app.py # Interface Streamlit
├── rag_pipeline.py # Pipeline RAG principal
├── llm_wrapper.py # Wrappers pour les LLM
├── embeddings.py # Gestion des embeddings
├── ingest.py # Ingestion des documents
├── data/ # Documents PDF à traiter
├── db/


## �� Configuration

### Variables d'environnement (.env)
```env
CLAUDE_API_KEY=your_claude_api_key_here
```

### Modèles supportés
- **Qwen3** : Modèle local via Ollama (gratuit)
- **Claude** : API Anthropic (payant)

## 🤝 Contribution

Les contributions sont les bienvenues ! N'hésitez pas à :
1. Fork le projet
2. Créer une branche pour votre fonctionnalité
3. Commiter vos changements
4. Pousser vers la branche
5. Ouvrir une Pull Request

## �� Licence

Ce projet est sous licence MIT. Voir le fichier `LICENSE` pour plus de détails.

## ⚠️ Sécurité

- Ne jamais commiter votre clé API dans le code
- Utilisez toujours des variables d'environnement pour les secrets
- Le fichier `.env` est automatiquement ignoré par Git
