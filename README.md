# Can Small Language Models Be Fine-Tuned to Reliably Reason about Cardinal Directions?

Official code, datasets, and evaluation results for the paper **"Can Small Language Models Be Fine-Tuned to Reliably Reason about Cardinal Directions?"** by Dimitrios Andreakis, Robert E. Blackwell, Anthony G. Cohn, and Manolis Koubarakis.

[![arXiv](https://img.shields.io/badge/arXiv-2611.41807-b31b1b.svg)](https://arxiv.org/abs/2611.41807)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

## Repository Structure

```text
.
├── COSIT benchmark/              # COSIT-CD benchmark (5,760 questions & ground-truth answers)
├── Training data/
│   ├── 1/ ... 11/                # Diagnostic ablation splits (train/eval JSONs & split scripts)
│   ├── MVD/                      # Minimum Viable Dataset generators and JSONL splits
│   └── StepGame/                 # Filtered 1- and 2-hop cardinal StepGame splits
├── gemma-3-1b-it/                # Primary experiments on google/gemma-3-1b-it
│   ├── Graphs/                   # Plotting scripts and generated figures (PDF/PNG)
│   ├── Results/                  # Evaluation CSVs and JSON summaries across all settings
│   ├── zero-shot.py              # Zero-shot baseline evaluation
│   ├── few-shot.py               # 16-shot In-Context Learning evaluation
│   ├── many-shot.py              # 400-shot In-Context Learning evaluation
│   ├── fine_tune_11_experiments.py
│   ├── evaluate_11_experiments.py
│   ├── fine_tune_on_MVD_SFT.py
│   ├── fine_tune_on_MVD_Standard_Trainer.py
│   ├── fine_tune_on_stepgame_SFT.py
│   ├── fine_tune_on_stepgame_Standard.py
│   ├── evaluate_on_entire_COSIT.py
│   ├── evaluate_on_benchmarks.py # General intelligence retention (PIQA, ARC, GSM8K, StepGame)
│   └── stepgame.yaml             # Custom lm-eval task configuration
├── Llama-3.2-1B-Instruct/        # MVD fine-tuning & evaluation for meta-llama/Llama-3.2-1B-Instruct
├── Qwen3.5-0.8B/                 # MVD fine-tuning & evaluation for Qwen/Qwen3.5-0.8B
├── Qwen3.5-2B/                   # MVD fine-tuning & evaluation for Qwen/Qwen3.5-2B
├── requirements.txt              # Python environment dependencies
└── LICENSE
```

## Setup

1. Create a Python virtual environment and install dependencies:
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. Authenticate with Hugging Face to access gated base checkpoints (`google/gemma-3-1b-it`, `meta-llama/Llama-3.2-1B-Instruct`):
   ```bash
   huggingface-cli login
   ```

## Dataset & Naming Conventions

* **Diagnostic Ablations (`1`–`11`):** Correspond directly to Experiments 1–11 in Table 1 of the paper (1: Uniform Baseline, 2: T1-only, 3: T1/T3/T5 conflict, 4: Withheld T4, 5: Withheld target direction, 6–8: Stratified splits, 9–10: Out-of-distribution locomotion/subject, 11: Withheld spatial operands).
* **MVD Vocabulary (`Same` vs. `Diff`):** `Same` uses in-distribution subjects/verbs from `COSIT-CD`; `Diff` uses strictly out-of-distribution vocabulary.
* **MVD Syntactic Progression:** Base MVD (T1/T5) $\rightarrow$ `T2T6` (+ orientation distractors) $\rightarrow$ `T3` (+ midpoint/landmark clauses) $\rightarrow$ `Ultimate` (+ T4 axial distractors across all 6 templates).
* **Training Regimens (`SFT` vs. `Standard`):** `SFT` masks prompt tokens (`labels = -100`) to compute loss exclusively on the target direction; `Standard` computes cross-entropy loss across the full sequence. Unless suffixed otherwise, MVD runs include the conversational system prompt in both training and evaluation.

## Citation

```bibtex
@article{andreakis2026cardinal,
  title   = {Can Small Language Models Be Fine-Tuned to Reliably Reason about Cardinal Directions?},
  author  = {Andreakis, Dimitrios and Blackwell, Robert E. and Cohn, Anthony G. and Koubarakis, Manolis},
  journal = {arXiv preprint arXiv:2611.41807},
  year    = {2026}
}
```
