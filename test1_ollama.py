"""Send a single prompt to the local Ollama generation endpoint.

Run manually with llama3.2 installed. The main guard keeps test discovery
offline. Streaming is disabled so the entire reply is one JSON document.
"""

import requests


if __name__ == "__main__":
    r = requests.post(
        "http://127.0.0.1:11434/api/generate",
        json={"model": "llama3.2", "prompt": "Hola, dime 3 capitales de Europa.", "stream": False},
        timeout=30,
    )
    r.raise_for_status()
    # The generate endpoint returns plain completion text under response.
    print(r.json()["response"])
