# AdaRetrieval

Official implementation of **AdaRetrieval: Towards Effective In-context Cross-domain Knowledge Transfer via Representation-adaptation-based Retrieval** (EMNLP 2026 submission).

## Overview

Large language models (LLMs) excel at reasoning, but improving their performance on specialized domains typically requires costly human annotations. Retrieval-augmented in-context learning (ICL) offers a parameter-free alternative by retrieving cross-domain demonstrations at inference time. However, conventional retrieval methods compute cosine similarity in **unaligned latent spaces**, which often favors superficial lexical overlap over underlying logical semantics and yields misaligned pseudo-positive examples.

**AdaRetrieval** addresses this by projecting source-domain demonstrations into a target-aligned representation space before retrieval. A lightweight **residual MLP adapter** is trained with:

- **MMD loss** — aligns source and target feature distributions in an RKHS
- **Semantic regularization loss** — preserves pairwise cosine similarities among source samples to prevent negative transfer

At inference time, the frozen LLM retrieves structurally isomorphic cross-domain demonstrations via aligned-space similarity and performs zero-shot reasoning with Chain-of-Thought (CoT) prompting.

<p align="center">
  <b>Pipeline</b>: Representation Adaptation → Adapted Retrieval → ICL Inference
</p>

## Repository Structure

```
.
├── data/                          # Cross-domain reasoning datasets
│   ├── AR-LSAT/
│   ├── commonsense/
│   ├── FOLIO/
│   ├── gsm8k/
│   ├── LogicalDeduction/
│   ├── ProntoQA/
│   └── ProofWriter/
├── script/
│   └── run_pipeline_1.sh        # End-to-end batch experiment script
├── step1_selector_mlp.py          # Phase 1: train adapter & retrieve demos
├── step1_generate_context_rep.py  # Symmetric context repetition (auxiliary)
├── step2_inference.py           # Phase 2: vLLM-based ICL inference
├── vis.py                         # Standalone T-SNE visualization
└── vis.ipynb                      # Interactive visualization notebook
```

**Domain abbreviations used in the paper:** P = ProofWriter, L = LogicalDeduction, F = FOLIO, G = GSM8K, C = CommonsenseQA.

Each dataset directory contains:
- `*_train_cot.json` / `*_dev_cot.json` — CoT-annotated splits for adapter training and evaluation
- Raw splits (`train.json`, `dev.json`, etc.) where applicable

## Installation

```bash
pip install torch transformers vllm numpy scikit-learn matplotlib tqdm
```

**Requirements:**
- Python ≥ 3.9
- CUDA-capable GPU(s) recommended (4 GPUs used in default scripts)
- A locally available HuggingFace-format LLM (e.g., `Qwen2.5-3B-Instruct`)

## Quick Start

### Step 1: Train Adapter & Retrieve Demonstrations

Train the residual MLP adapter on source/target representations, then retrieve top-K cross-domain demonstrations for each target test query:

```bash
python step1_selector_mlp.py \
    --model_path /path/to/Qwen2.5-3B-Instruct \
    --source_path data/FOLIO/FOLIO_train_cot.json \
    --target_train_path data/LogicalDeduction/LogicalDeduction_train_cot.json \
    --target_test_path data/LogicalDeduction/LogicalDeduction_dev_cot.json \
    --k_shot 3 \
    --layer_idx 15 \
    --output_json tmp/prompts_folio_to_ld.json \
    --tsne_output tsne/tsne_folio_ld.pdf
```

### Step 2: ICL Inference with vLLM

Run inference on the retrieved prompts:

```bash
python step2_inference.py \
    --model_path /path/to/Qwen2.5-3B-Instruct \
    --input_json tmp/prompts_folio_to_ld.json \
    --tp_size 4 \
    --output_file tmp/results_folio_to_ld.json
```

The script reports accuracy by comparing extracted answers against ground truth.

## Method Details

### Residual Adapter

```
Ã_θ(h_S) = h_S + MLP_θ(h_S)
```

Features are extracted from the l-th hidden layer of a frozen LLM. The adapter maps source representations into a pseudo-target space while preserving original semantics via the residual connection.

### Training Objective

```
L_total = L_MMD + λ · L_Sem
```

- **L_MMD**: Multiple-kernel Maximum Mean Discrepancy between mapped source and target distributions
- **L_Sem**: MSE between pairwise cosine similarity matrices before and after mapping


## Citation



## License

This project is released for research purposes. Please refer to individual dataset licenses for data usage terms.
