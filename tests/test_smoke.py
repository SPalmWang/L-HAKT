import json
from pathlib import Path

from src.agents.student_agent import generate_synthetic
from src.agents.teacher_agent import run_teacher
from src.data.preprocess import preprocess
from src.evaluate import build_model_from_checkpoint, evaluate_model
from src.graph.build_graph import build_and_save_graphs
from src.train import train
from src.data.dataset_base import LHAKTDataset
from src.data.collate import kt_collate

import torch
from torch.utils.data import DataLoader


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_lhakt_smoke_pipeline(tmp_path):
    raw = tmp_path / "raw"
    proc = tmp_path / "processed"
    _write(raw / "q2c.csv", "ques,skill\n1,10\n2,10\n3,11\n4,12\n")
    seq = "4\n1,2,3,4\n1,0,1,1\n4\n2,3,4,1\n0,1,1,0\n4\n1,3,2,4\n1,1,0,1\n"
    _write(raw / "train.txt", seq)
    _write(raw / "test.txt", seq)
    cfg = {
        "dataset": {
            "name": "smoke",
            "raw_dir": str(raw),
            "processed_dir": str(proc),
            "q2c_file": "q2c.csv",
            "train_sequence_file": "train.txt",
            "test_sequence_file": "test.txt",
            "has_text": False,
            "has_image": False,
            "train_ratio": 0.6,
            "valid_ratio": 0.2,
            "test_ratio": 0.2,
            "min_seq_len": 3,
            "max_seq_len": 5,
        },
        "training": {
            "seed": 3,
            "batch_size": 2,
            "epochs": 1,
            "max_train_batches": 2,
            "lr": 0.01,
            "weight_decay": 0.0,
            "embed_dim": 8,
            "hidden_dim": 8,
            "graph_layers": 1,
            "dropout": 0.0,
            "alpha_contrastive": 0.01,
            "contrastive_temperature": 0.2,
            "curvature_init": 1.0,
            "trainable_curvature": True,
            "use_history_features": True,
            "history_feature_mode": "enhanced",
            "use_aux_gru": True,
            "use_concept_attention": True,
            "use_rasch_residual": True,
            "init_rasch_difficulty_from_stats": True,
            "use_lightweight_skill_state": True,
            "use_target_history_attention": True,
            "use_source_embedding": True,
            "use_dynamic_skill_state": True,
            "use_dynamic_rasch_logit": True,
            "dynamic_rasch_scale": 5.0,
            "synthetic_loss_weight": 0.2,
            "device": "cpu",
        },
        "student_agent": {"num_students": 2, "max_sequence_length": 4},
        "llm": {"mode": "disabled"},
        "output": {"dir": str(tmp_path / "outputs")},
    }
    preprocess(cfg)
    run_teacher(cfg)
    generate_synthetic(cfg)
    build_and_save_graphs(cfg)
    metrics = train(cfg)
    assert 0.0 <= metrics["acc"] <= 1.0
    assert (tmp_path / "outputs" / "best.pt").exists()
    assert (tmp_path / "outputs" / "metrics.json").exists()

    device = torch.device("cpu")
    model, qid_to_idx = build_model_from_checkpoint(cfg, tmp_path / "outputs" / "best.pt", device)
    ds = LHAKTDataset(proc / "test.jsonl", qid_to_idx, 5)
    loader = DataLoader(ds, batch_size=2, collate_fn=kt_collate)
    eval_metrics = evaluate_model(model, loader, device)
    assert "auc" in eval_metrics
