from __future__ import annotations

import requests


class OllamaGenerator:
    def __init__(self, base_url: str, model: str, timeout_seconds: int = 60) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds

    def generate(self, prompt: str) -> str:
        try:
            response = requests.post(
                f"{self.base_url}/api/generate",
                json={"model": self.model, "prompt": prompt, "stream": False},
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()
            payload = response.json()
            return payload.get("response", "").strip()
        except requests.RequestException as exc:
            raise RuntimeError(
                f"Unable to reach Ollama at {self.base_url}: {exc}"
            ) from exc

    def stream(self, prompt, on_text):
        import json

        answer = ""
        try:
            with requests.post(
                f"{self.base_url}/api/generate",
                json={"model": self.model, "prompt": prompt, "stream": True},
                timeout=self.timeout_seconds,
                stream=True,
            ) as response:
                response.raise_for_status()
                for line in response.iter_lines():
                    if not line:
                        continue
                    row = json.loads(line)
                    if "error" in row:
                        raise RuntimeError("Local generation failed")
                    answer += row.get("response", "")
                    on_text(answer)
                    if row.get("done"):
                        return answer.strip()
        except requests.RequestException as exc:
            raise RuntimeError("Local generation failed") from exc
        raise RuntimeError("Interrupted generation")


def cloud_answer(prompt):
    import os

    if not os.getenv("OPENAI_API_KEY") or not os.getenv("DOCMIND_OPENAI_MODEL"):
        raise ValueError("Configure the cloud model and API key")
    try:
        response = requests.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"]},
            json={
                "model": os.environ["DOCMIND_OPENAI_MODEL"],
                "store": False,
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=90,
            allow_redirects=False,
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"] or ""
    except (requests.RequestException, KeyError, IndexError, TypeError) as exc:
        raise RuntimeError("Cloud generation failed") from exc
