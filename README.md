# Arithmetic reasoning with multi-module LoRA and GRPO

**Kaggle public score: 0.93333 | Validation accuracy: 94.00% | Trainable parameters: 961,536**

This approach adapts Qwen2.5-0.5B-Instruct using digit-level supervised fine-tuning (SFT), followed by Group Relative Policy Optimization (GRPO). The original model weights remain frozen. The selected GRPO adapter is from step 300.

## Architecture

LoRA adapters are applied across all 24 transformer layers to `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj` (rank 2, alpha 4), and `down_proj` (rank 1, alpha 2). Dropout is 0.05, bias is none. Total trainable parameters: 961,536 (96.15% of the one-million limit).

## Training

The supplied data contains 1,800 training, 300 validation and 600 test questions. In the executed trace-mode run, `traces.py` constructs digit/carry or digit/borrow targets exclusively from the training questions and checks the final answers against the supplied labels. SFT masks prompt tokens from the loss. GRPO uses the original correctness reward (1.0 correct, 0.1 formatted wrong, 0 otherwise) and triples the sampling weight of training questions answered incorrectly by the selected SFT model. No validation or test answers are used for weight updates.

| Setting | SFT | GRPO |
|---|---|---|
| Training budget | 30 epochs | 600 steps |
| Learning rate | 3e-4 | 5e-6 |
| Microbatch / accumulation | 8 / 2 | 2 / 4 |
| Scheduler | Cosine, 5% warmup | Trainer default |
| Generation group | — | 8 |
| Temperature | — | 1.0 |
| KL coefficient | — | 0 |
| Seed | 42 | 42 |
| GPU | Tesla T4 | Tesla T4 |
| Measured training time | 62m 28s | 46m 9s |
| Peak allocated memory | 3.58 GiB | 1.41 GiB |

## Results

| Model | Easy | Medium | Hard | Overall |
|---|---:|---:|---:|---:|
| Frozen model, original prompt | 95% | 42% | 3% | 46.67% |
| Supplied GRPO baseline | 96% | 43% | 2% | 47.00% |
| Frozen model, trace prompt | 84% | 38% | 2% | 41.33% |
| SFT checkpoint 452 (epoch 4) | 100% | 99% | 82% | 93.67% |
| SFT + GRPO checkpoint 300 | 100% | 100% | 82% | **94.00%** |

GRPO improved validation accuracy by one question (0.33 percentage points). Checkpoints 300, 500 and 600 tied on overall validation accuracy; the code selected the first maximum (300). The user-reported Kaggle public score is 0.93333; the private score is unknown. Training time for SFT and GRPO combined was 1h 48m 37s, excluding evaluation and setup. The original baseline used 540,672 parameters and 150 steps. Its separate training time was approximately 4m 32s.

![SFT loss](sft/loss.png)

![GRPO reward](grpo/reward.png)

## Repository contents

- `Arithmetic_Multi_ModuleLoRA+GRPO_Approach.ipynb`: executed Colab notebook, with outputs.
- `final/`: exact exported training, reward, trace, common and inference scripts, pinned dependencies, selected configuration and final adapter including tokenizer files.
- `final/submission.csv`: 600 saved predictions, in sample submission ID order.
- `sft/`, `grpo/`: measured training histories, scores, statistics, plots and selected validation completions.
- `original_baseline/`: original baseline predictions, history and statistics.
- `base.json`: frozen-model results under the trace prompt.
- `docs/`: two-page approach PDF.

## Reproduce the submission

Use a CUDA GPU (Tesla T4 was used in the recorded run). Obtain the original competition data separately; the source datasets are not redistributed here. From the directory containing this README:

```bash
python -m pip install -r final/requirements.txt
python final/reward.py
python final/infer.py --final final --data data/test.csv --sample data/sample_submission.csv --output reproduced_submission.csv
```

The inference script loads the original Qwen model and the saved adapter. It uses a fixed prompt and parser, one greedy completion per question and a maximum of 128 new tokens. It does not import `traces.py` or use arithmetic code to calculate test answers. The saved adapter contains tokenizer artifacts, but the original inference script loads the tokenizer from the base-model repository. The base-model revision and PyTorch/CUDA versions are not pinned in the exported requirements, so exact cross-environment reproducibility is not guaranteed.

## Reproduce training

Use the executed notebook with the original `project2_starterkit.zip`, or run the exported scripts from a directory containing `train.csv` and `validation.csv`. For example, from this README directory with data in `data/`:

```bash
mkdir -p runs
cd data
python ../final/baseline.py predict --data validation.csv --output ../runs/frozen.csv
python ../final/baseline.py train --steps 150 --output ../runs/baseline
python ../final/baseline.py predict --adapter ../runs/baseline/adapter --data validation.csv --output ../runs/baseline/validation.csv
```

The training script copies its source files from its current working directory at export time. For a full fresh run, first copy the four competition CSV files into a separate working directory alongside all the Python scripts and requirements from `final/`, then run:

```bash
python train.py --output ./runs/trace --trace
```

Use `--trace` only if programmatically derived training traces are explicitly permitted. Without it, the script runs the distinct answer-only experiment, which does not reproduce the reported score. The selected checkpoint is exported to `runs/trace/final/`. The best SFT adapter and intermediate GRPO adapters are not present in the supplied bundle; the notebook and histories document their evaluation but reproducing their weights requires retraining or obtaining the original checkpoints from Drive.

## Limitations and course compliance

The model still struggles with some hard compound arithmetic questions. The architecture and structured SFT were changed together, so their individual causal contributions are not established. Full competition rules, including permission for generated training traces and public redistribution of predictions, checkpoints and validation artifacts, have not been independently confirmed. Confirm these before publishing this repository or relying on the submission for grading. The supplied public score is reported separately from validation accuracy.
