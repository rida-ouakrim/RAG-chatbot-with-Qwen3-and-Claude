import subprocess
import requests
import os
from dotenv import load_dotenv

# Charger les variables d'environnement
load_dotenv()

MODEL_NAME = "qwen3:4b"

# Utilisation d'une variable d'environnement pour la clé API
CLAUDE_API_KEY = os.getenv("CLAUDE_API_KEY", "")
CLAUDE_API_URL = "https://api.anthropic.com/v1/messages"
CLAUDE_MODEL = "claude-3-opus-20240229"

def truncate_context(context: str, max_chars: int = 1500) -> str:
    if len(context) <= max_chars:
        return context
    truncated = context[:max_chars]
    last_newline = truncated.rfind("\n")
    if last_newline != -1:
        truncated = truncated[:last_newline]
    return truncated + "\n...[truncated]"

def clean_response(response: str) -> str:
    lines = response.splitlines()
    cleaned = [
        line for line in lines
        if not line.strip().lower().startswith("thinking")
        and not line.strip().lower().startswith("okay")
        and not line.strip().lower().startswith("so, the answer")
        and not line.strip().lower().endswith("done thinking.")
    ]
    return "\n".join(cleaned).strip()

def generate_answer(prompt: str, context: str) -> str:
    context = truncate_context(context)

    full_prompt = f"""You are an assistant that responds directly and simply, without explaining your reasoning or suggesting multiple options. You must only provide the best possible answer, without introspection, justification, or alternatives.

Always respond in the same language as the user's question.

If the user says "bonjour" (in any casing), answer only: "Bonjour. Comment puis-je vous aider ?"

Context:
{context}

Question:
{prompt}

Concise answer:
"""

    try:
        result = subprocess.run(
            ["ollama", "run", MODEL_NAME, full_prompt],
            capture_output=True,
            text=True,
            check=True,
            encoding='utf-8'
        )
        response = result.stdout.strip()
        return clean_response(response)

    except subprocess.CalledProcessError as e:
        print("[❌] Erreur lors de l’appel à Ollama :", e)
        return "Erreur lors de la génération de réponse."

def generate_answer_claude(prompt: str, context: str) -> str:
    context = truncate_context(context)
    full_prompt = f"""You are an assistant that responds directly and simply, without explaining your reasoning or suggesting multiple options. You must only provide the best possible answer, without introspection, justification, or alternatives.

Always respond in the same language as the user's question.

If the user says 'bonjour' (in any casing), answer only: 'Bonjour. Comment puis-je vous aider ?'

Context:
{context}

Question:
{prompt}

Concise answer:"""
    headers = {
        "x-api-key": CLAUDE_API_KEY,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json"
    }
    data = {
        "model": CLAUDE_MODEL,
        "max_tokens": 512,
        "messages": [
            {"role": "user", "content": full_prompt}
        ]
    }
    try:
        response = requests.post(CLAUDE_API_URL, headers=headers, json=data, timeout=30)
        response.raise_for_status()
        result = response.json()
        # Claude v1 renvoie la réponse dans result['content'][0]['text']
        if "content" in result and isinstance(result["content"], list) and len(result["content"]) > 0:
            answer = result["content"][0].get("text", "")
            return clean_response(answer)
        return "[❌] Réponse vide de Claude."
    except Exception as e:
        print(f"[❌] Erreur lors de l'appel à Claude : {e}")
        return "Erreur lors de la génération de réponse avec Claude."
