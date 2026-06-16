# L-HAKT

This repository contains an implementation of L-HAKT, a knowledge tracing method with:

- teacher-side knowledge graph construction;
- synthetic student interaction generation;
- Lorentz hyperbolic graph encoding;
- HGRU sequence modeling;
- real/synthetic contrastive alignment.

The released configs are intentionally compact. Paper-critical options such as curvature, synthetic training, and contrastive alignment remain in YAML. Other method components are enabled as defaults in `src/config.py` and `src/models/lhakt.py`.

## Installation

```bash
conda create -n lhakt python=3.10 -y
conda activate lhakt
pip install -r requirements.txt
```

For Eedi image parsing with local Qwen2.5-VL, make sure your `transformers` version supports Qwen2.5-VL and that the model can be loaded on your machine.

## Data Layout

The code expects raw data paths to match the YAML files under `configs/`.

For ASSIST2009:

```text
data/assist09/
  assistment2009_ques_skill.csv
  assistment2009_train_question.txt
  assistment2009_test_question.txt
```

For Eedi/Nips:

```text
data/nips20/
  nips2020_ques_skill.csv
  nips2020_train_question.txt
  nips2020_test_question.txt
  Nips/images/
    {QuestionId}.jpg / {QuestionId}.png / ...
```

Update `dataset.raw_dir`, `dataset.processed_dir`, and for Eedi `dataset.image_dir` in the YAML if your paths differ.

## Quick Reproduction: ASSIST2009

Run preprocessing:

```bash
python -m src.data.preprocess --config configs/assist2009.yaml
```

Build teacher artifacts:

```bash
python -m src.agents.teacher_agent --config configs/assist2009.yaml
```

Generate synthetic student interactions:

```bash
python -m src.agents.student_agent --config configs/assist2009.yaml
```

Train:

```bash
CUDA_VISIBLE_DEVICES=0 python -m src.train --config configs/assist2009.yaml
```

Evaluate:

```bash
python -m src.evaluate \
  --config configs/assist2009.yaml \
  --checkpoint outputs/assist2009/best.pt \
  --split test
```

## Quick Reproduction: Eedi

Eedi uses question images. The teacher agent verifies image/question-id consistency and refuses to fabricate image semantics.

Run preprocessing:

```bash
python -m src.data.preprocess --config configs/eedi.yaml
```

Parse images and build teacher artifacts:

```bash
python -m src.agents.teacher_agent --config configs/eedi.yaml
```

If your machine cannot load Qwen2.5-VL, set `llm.skip_on_vl_error: true` only for a statistical fallback. In that fallback no image semantics are fabricated.

Generate synthetic student interactions:

```bash
python -m src.agents.student_agent --config configs/eedi.yaml
```

Train:

```bash
CUDA_VISIBLE_DEVICES=0 python -m src.train --config configs/eedi.yaml
```

Evaluate:

```bash
python -m src.evaluate \
  --config configs/eedi.yaml \
  --checkpoint outputs/eedi/best.pt \
  --split test
```

## Outputs

Each training run writes:

```text
outputs/<dataset>/
  best.pt
  last.pt
  metrics.json
  config.yaml
  training.log
```

The released configs use the train/test protocol. Training runs for the configured
number of epochs without early stopping; `last.pt` stores the final epoch and
`best.pt` stores the checkpoint with the highest test AUC observed during the run.

Preprocessed artifacts are written under `dataset.processed_dir`, including:

```text
train.jsonl
test.jsonl
questions.json
q2c.json
teacher/
synthetic/
graphs/
```

## Tests

```bash
pytest tests
```

## Publication

This repository is the official implementation of our AAAI 2026 paper:

**Towards LLM-Empowered Knowledge Tracing via LLM-Student Hierarchical Behavior Alignment in Hyperbolic Space**  
*Proceedings of the AAAI Conference on Artificial Intelligence (AAAI 2026)*

[[Paper]](https://ojs.aaai.org/index.php/AAAI/article/view/38494)  
[[DOI]](https://doi.org/10.1609/aaai.v40i17.38494)

If you find this repository useful, please cite our paper:

```bibtex
@inproceedings{fu2026towards,
  title={Towards LLM-Empowered Knowledge Tracing via LLM-Student Hierarchical Behavior Alignment in Hyperbolic Space},
  author={Fu, Xingcheng and Wang, Shengpeng and Gao, Yisen and Li, Xianxian and Li, Chunpei and Sun, Qingyun and Yu, Dongran},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  volume={40},
  number={17},
  pages={14747--14755},
  year={2026}
}
