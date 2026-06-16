from src.agents.student_agent import QuestionBank, StudentSimulator
import random


def test_select_question_uses_related_knowledge_map():
    qb = QuestionBank()
    q_a = {"qid": "a", "knowledge_points": ["A"], "difficulty": 2}
    q_b = {"qid": "b", "knowledge_points": ["B"], "difficulty": 2}
    qb.questions = [q_a, q_b]
    qb.knowledge_map["A"].append(q_a)
    qb.knowledge_map["B"].append(q_b)
    sim = StudentSimulator({"nodes": ["A", "B"], "edges": [{"source": "A", "target": "B"}]}, random.Random(7))
    sim.rng.random = lambda: 0.1
    selected = sim._select_question(qb, ["A"])
    assert selected["qid"] == "b"
