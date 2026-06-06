import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, Optional
from urllib import request, error

from src.config import ensure_dir
from src.llm.prompts import repair_json_prompt


class LLMError(RuntimeError):
    pass


class LLMClient:
    def __init__(self, cfg: Dict[str, Any], dataset: str, cache_dir: str | Path):
        self.cfg = cfg or {}
        self.dataset = dataset
        self.cache_dir = ensure_dir(cache_dir)
        self.mode = self.cfg.get("mode", "disabled")

    def cache_key(self, question_id: str, prompt: str) -> str:
        model = self.cfg.get("model") or self.cfg.get("model_name") or self.mode
        prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        raw = json.dumps(
            {"model": model, "dataset": self.dataset, "question_id": str(question_id), "prompt_hash": prompt_hash},
            sort_keys=True,
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def call_json(self, question_id: str, prompt: str, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        key = self.cache_key(question_id, prompt)
        cache_file = self.cache_dir / f"{key}.json"
        if cache_file.exists():
            with cache_file.open("r", encoding="utf-8") as f:
                cached = json.load(f)
            if cached is None:
                raise LLMError(f"Cached LLM response is None for question_id={question_id}, key={key}")
            return cached

        retry = int(self.cfg.get("retry", 3))
        last_error: Optional[BaseException] = None
        last_text = ""
        for attempt in range(1, retry + 1):
            try:
                text = self._call(prompt if attempt == 1 else repair_json_prompt(last_text, str(last_error)))
                last_text = text
                data = self._parse_json(text)
                with cache_file.open("w", encoding="utf-8") as f:
                    json.dump(data, f, ensure_ascii=False, indent=2)
                return data
            except Exception as exc:
                last_error = exc
                time.sleep(min(2**attempt, 8))
        ctx = json.dumps(context or {}, ensure_ascii=False)[:2000]
        raise LLMError(
            f"LLM JSON generation failed for question_id={question_id} after {retry} attempts. "
            f"Last error={last_error}. Context={ctx}. Last output={last_text[:2000]}"
        ) from last_error

    def _call(self, prompt: str) -> str:
        if self.mode == "api":
            return self._call_openai_compatible(prompt)
        if self.mode in ("disabled", None):
            raise LLMError("LLM mode is disabled; cannot call model.")
        raise LLMError(f"Unsupported text LLM mode for LLMClient: {self.mode}")

    def _call_openai_compatible(self, prompt: str) -> str:
        base_url = str(self.cfg.get("base_url", "")).rstrip("/")
        api_key = self.cfg.get("api_key", "")
        if not base_url:
            raise LLMError("llm.base_url is required for api mode")
        payload = {
            "model": self.cfg.get("model"),
            "messages": [{"role": "user", "content": prompt}],
            "temperature": float(self.cfg.get("temperature", 0.2)),
            "max_tokens": int(self.cfg.get("max_tokens", 2048)),
        }
        req = request.Request(
            f"{base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
            method="POST",
        )
        try:
            with request.urlopen(req, timeout=float(self.cfg.get("timeout", 120))) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except error.URLError as exc:
            raise LLMError(f"OpenAI-compatible API request failed: {exc}") from exc
        try:
            return data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"Unexpected API response schema: {data}") from exc

    @staticmethod
    def _parse_json(text: str) -> Dict[str, Any]:
        if text is None:
            raise LLMError("LLM returned None")
        cleaned = text.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.strip("`")
            if cleaned.lower().startswith("json"):
                cleaned = cleaned[4:].strip()
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start >= 0 and end >= start:
            cleaned = cleaned[start : end + 1]
        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            if "Invalid \\escape" not in str(exc):
                raise
            repaired = _escape_invalid_json_backslashes(cleaned)
            data = json.loads(repaired)
        if not isinstance(data, dict):
            raise LLMError(f"LLM JSON root must be object, got {type(data).__name__}")
        return data


def _escape_invalid_json_backslashes(text: str) -> str:
    valid = {'"', "\\", "/", "b", "f", "n", "r", "t", "u"}
    out = []
    i = 0
    while i < len(text):
        ch = text[i]
        if ch != "\\":
            out.append(ch)
            i += 1
            continue
        nxt = text[i + 1] if i + 1 < len(text) else ""
        if nxt in valid:
            out.append(ch)
            if nxt:
                out.append(nxt)
                i += 2
            else:
                i += 1
        else:
            out.append("\\\\")
            i += 1
    return "".join(out)
