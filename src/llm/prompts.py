import json
from typing import Any, Dict


def teacher_text_prompt(question: Dict[str, Any]) -> str:
    payload = {
        "question_id": question.get("question_id"),
        "question_text": question.get("question_text", ""),
        "known_concepts": question.get("concept_ids", []),
    }
    return (
        "Extract educational metadata from the following question. "
        "Return strict JSON only with keys: knowledge_points(list[str]), "
        "hierarchy(list[{parent:str, child:str}]), dependencies(list[{source:str, target:str}]), "
        "difficulty(float from 1 to 5). Do not invent missing question text.\n"
        f"{json.dumps(payload, ensure_ascii=False)}"
    )


def teacher_image_prompt() -> str:
    return (
        "Read the math problem image and return strict JSON only with keys: "
        "question_text, options(list[str]), knowledge_points(list[str]), "
        "hierarchy(list[{parent:str, child:str}]), dependencies(list[{source:str, target:str}]), "
        "difficulty(float from 1 to 5). If text is unreadable, say so in question_text."
    )


def repair_json_prompt(bad_output: str, error: str) -> str:
    return (
        "Repair the following model output into valid strict JSON. "
        "Preserve all available information and add no unsupported facts.\n"
        f"Error: {error}\nOutput:\n{bad_output}"
    )
