"""Check the local chat endpoint used by the railway CLI.

Run manually with llama3.2 installed. The main guard keeps test discovery
offline. Streaming is disabled so the entire reply is one JSON document.
"""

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
    # Chat returns a message object containing both role and content.
    print(r.json()["message"]["content"])
