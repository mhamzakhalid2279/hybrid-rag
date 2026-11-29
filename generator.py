"""Prompt construction with numbered citations, and answer generation with a local Ollama model."""
import requests

SYSTEM = ("You are a precise research assistant. Answer ONLY from the numbered context passages. "
          "Cite passages like [1] or [2][3] after each claim. If the context does not contain the answer, "
          "say \"I could not find this in the documents.\"")


def build_prompt(question: str, hits) -> str:
    blocks = [f"[{i}] ({h.chunk.source}, p.{h.chunk.page})\n{h.chunk.text}" for i, h in enumerate(hits, 1)]
    return "Context:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}\nAnswer:"


class OllamaLLM:
    """Calls a model served by Ollama (https://ollama.com) on this computer."""

    def __init__(self, model: str = "llama3.2", host: str = "http://localhost:11434", temperature: float = 0.1):
        self.model, self.host, self.temperature = model, host.rstrip("/"), temperature

    def generate(self, prompt: str, system: str = SYSTEM) -> str:
        try:
            r = requests.post(f"{self.host}/api/chat", timeout=300, json={
                "model": self.model, "stream": False, "options": {"temperature": self.temperature},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}]})
            r.raise_for_status()
        except requests.ConnectionError:
            raise SystemExit(f"Could not reach Ollama at {self.host}. Start it with `ollama serve` "
                             f"and pull the model with `ollama pull {self.model}`.")
        return r.json()["message"]["content"].strip()
