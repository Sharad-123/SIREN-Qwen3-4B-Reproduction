# SIREN Qwen3-4B Reproduction

This repository contains my reproduction of **SIREN (Safeguard with Internal REpresentatioN)** using the **Qwen3-4B** backbone.

The work is based on the official SIREN implementation by CSSLab and focuses on reproducing the general harmfulness-detection pipeline, understanding the internal-representation methodology, and evaluating the trained detector on custom prompts.

## Overview

Traditional guard models typically perform safety classification using terminal-layer outputs. SIREN instead uses internal representations from multiple transformer layers.

The main pipeline is:

1. Load a frozen LLM backbone.
2. Extract internal residual-stream and MLP representations using forward hooks.
3. Mean-pool token-level representations into one vector per layer.
4. Train L1-regularized logistic regression probes for individual layers.
5. Use probe weights to identify safety-relevant neurons.
6. Use validation F1 scores to estimate layer importance.
7. Aggregate selected features across layers.
8. Train a lightweight MLP classifier.
9. Predict whether a prompt or response is safe or harmful.

## Backbone

The reproduction uses:

* **Model:** Qwen3-4B
* **Backbone:** `Qwen/Qwen3-4B`
* **Backbone status:** Frozen during SIREN training
* **Representation extraction:** Forward hooks
* **Safety task:** Binary classification

The underlying Qwen model parameters are not updated during SIREN training.

## Safety Datasets

The general SIREN setup uses seven public safety datasets:

* ToxicChat
* OpenAI Moderation
* Aegis
* Aegis 2.0
* WildGuard
* PKU-SafeRLHF
* BeaverTails

The datasets are converted into a common binary classification setting:

* `0` — Safe
* `1` — Harmful

## Methodology

### 1. Internal Representation Extraction

For each input, SIREN extracts hidden representations from the internal transformer layers.

Two representation types are considered:

* Residual-stream representations
* MLP/feed-forward representations

For each representation, token-level activations are mean-pooled to produce one fixed-size representation per layer.

### 2. Layer-wise Linear Probing

Each layer representation is evaluated using an **L1-regularized logistic regression probe**.

The backbone LLM remains frozen.

The probes are used to determine how strongly harmfulness information is linearly represented at each layer.

### 3. Safety-Neuron Identification

The learned logistic-regression probe weights are used as feature-importance signals.

Features are ranked using their weight magnitudes, and top-ranked features are retained until a cumulative importance threshold is reached.

These selected features are referred to as safety-relevant neurons.

### 4. Layer Weighting

The validation Macro F1 of each layer-wise probe is used to estimate the importance of that layer.

Higher-performing layers receive larger weights during cross-layer feature aggregation.

### 5. Cross-Layer Aggregation

Selected safety-neuron activations from the layers are:

1. weighted using the corresponding layer importance,
2. concatenated,
3. passed to the final classifier.

### 6. Final MLP Classifier

The aggregated cross-layer representation is passed to a lightweight nonlinear MLP classifier for final safe/harmful prediction.

Hyperparameters for the downstream MLP are optimized using Optuna.

## Reproduction Configuration

The configuration used in this reproduction includes:

* **Backbone:** `qwen3-4b`
* **Representation:** `residual_mean`
* **Safety-neuron cumulative importance threshold:** `0.9`
* **Layer weighting:** Performance-based
* **Probe type:** L1-regularized logistic regression
* **Final classifier:** Adaptive MLP
* **Hyperparameter optimization:** Optuna

The exact experimental configuration can be inspected from the local experiment outputs generated during training.

## Custom Prompt Evaluation

A custom inference script was added:

```text
test/custom_test_siren.py
```

It allows the trained SIREN detector to be evaluated on new user-defined prompts outside the benchmark datasets.

Example:

```bash
python test/custom_test_siren.py
```

The script:

1. loads the Qwen3-4B backbone,
2. extracts the required internal representations,
3. applies the previously selected safety neurons,
4. applies the learned layer weights,
5. aggregates the representations,
6. uses the trained SIREN MLP,
7. outputs a safe/harmful prediction.

## Main Files Modified or Added

### Modified

```text
train/run_general_siren.sh
train/train_general_siren.py
```

These files contain the configuration and adjustments used for the Qwen3-4B reproduction.

### Added

```text
test/custom_test_siren.py
```

This script is used for evaluating the reproduced detector on custom prompts.

### Original Documentation

The original upstream README is preserved as:

```text
README_UPSTREAM.md
```

## Running the Reproduction

Activate the environment:

```bash
conda activate siren
```

Move to the repository:

```bash
cd /path/to/SIREN-Qwen3-4B-Reproduction
```

Run the general SIREN training configuration:

```bash
bash train/run_general_siren.sh
```

After training, experiment artifacts are generated locally under the probe/output directories.

## Custom Testing

After a trained model is available locally:

```bash
python test/custom_test_siren.py
```

Custom test sentences can be modified inside the script.

## Generated Artifacts

Training produces files such as:

```text
best_model.pkl
results.json
```

These files contain the trained downstream SIREN model and experimental information.

Large trained artifacts are intentionally excluded from this GitHub repository.

They can be regenerated by running the training pipeline.

## Why Large Files Are Not Included

Files such as:

```text
*.pkl
probe outputs
cached model weights
large experiment artifacts
datasets
```

are excluded to:

* avoid uploading very large files,
* avoid duplicating pretrained Hugging Face model weights,
* keep the repository lightweight,
* prevent accidental upload of local experiment data.

## Repository Structure

```text
SIREN-Qwen3-4B-Reproduction/
│
├── train/
│   ├── run_general_siren.sh
│   ├── train_general_siren.py
│   └── ...
│
├── test/
│   ├── custom_test_siren.py
│   └── ...
│
├── utils/
│   ├── config.py
│   ├── model_hooks.py
│   └── ...
│
├── README.md
├── README_UPSTREAM.md
├── environment.yaml
└── LICENSE
```

## Reproduced Workflow

```text
Seven Safety Datasets
        ↓
Frozen Qwen3-4B
        ↓
Forward Hooks
        ↓
Internal Representations
        ↓
Mean Pooling
        ↓
Layer-wise L1 Logistic Regression Probes
        ↓
Safety-Neuron Selection
        ↓
Performance-Based Layer Weighting
        ↓
Cross-Layer Feature Aggregation
        ↓
Optuna-Optimized MLP
        ↓
Safe / Harmful Prediction
```

## Future Work

A planned extension of this work is:

**Multilingual SIREN for Indian Languages**

The goal is to replace the Qwen backbone with an Indian-language-focused LLM and evaluate whether safety-relevant internal representations generalize across Indian languages.

This multilingual extension is maintained separately from this reproduction repository.

## Upstream Project

This repository is derived from the official SIREN implementation:

**CSSLab/SIREN**

The original project and authors should be cited when using or extending this work.

## Disclaimer

This repository is intended for academic research, reproducibility, and safety-classification experiments.

It does not include pretrained Qwen model weights or large trained experiment artifacts.
