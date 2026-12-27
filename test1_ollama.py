# test_ollama_generate.py
import requests


if __name__ == "__main__":
    r = requests.post(
        "http://127.0.0.1:11434/api/generate",
        json={"model": "llama3.2", "prompt": "Hola, dime 3 capitales de Europa.", "stream": False},
        timeout=30,
    )
    r.raise_for_status()
    print(r.json()["response"])
