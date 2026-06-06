import json
from pathlib import Path
from typing import Any, Dict

from PIL import Image

from src.llm.client import LLMClient, LLMError
from src.llm.prompts import teacher_image_prompt


class LocalVLClient:
    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = cfg or {}
        self.model = None
        self.processor = None

    def _load(self) -> None:
        if self.model is not None:
            return
        try:
            import torch
            from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        except ImportError as exc:
            raise LLMError("transformers/Qwen2.5-VL dependencies are not installed") from exc
        dtype_name = self.cfg.get("torch_dtype", "bfloat16")
        dtype = getattr(torch, dtype_name)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self.cfg["model_name"],
            torch_dtype=dtype,
            device_map=self.cfg.get("device_map", "auto"),
        )
        self.processor = AutoProcessor.from_pretrained(self.cfg["model_name"])

    def parse_image(self, image_path: str | Path) -> Dict[str, Any]:
        image_path = Path(image_path)
        if not image_path.exists():
            raise FileNotFoundError(f"Question image not found: {image_path}")
        self._load()
        messages = [{
            "role": "user",
            "content": [{"type": "image", "image": str(image_path)}, {"type": "text", "text": teacher_image_prompt()}],
        }]
        inputs = self.processor(
            text=self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True),
            images=[Image.open(image_path).convert("RGB")],
            return_tensors="pt",
        ).to(self.model.device)
        generated_ids = self.model.generate(**inputs, max_new_tokens=int(self.cfg.get("max_new_tokens", 512)))
        generated_ids = [
            out_ids[len(in_ids):]
            for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        text = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        return LLMClient._parse_json(text)
