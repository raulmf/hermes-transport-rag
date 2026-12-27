# test_ollama_chat.py
import requests


if __name__ == "__main__":
    payload = {
        "model": "llama3.2",
        "messages": [
            {"role": "user", "content": "Hola, ¿qué tal?"}
        ],
        "stream": False
    }
    r = requests.post("http://127.0.0.1:11434/api/chat", json=payload, timeout=30)
    r.raise_for_status()
    print(r.json()["message"]["content"])
