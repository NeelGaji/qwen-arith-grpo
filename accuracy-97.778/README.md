# MLP-Focused LoRA with Partial-Product SFT and GRPO

NYU Tandon — Deep Learning, Fall 2026 | Project 2

This experiment fine-tunes Qwen2.5-0.5B-Instruct for integer arithmetic using MLP-focused LoRA, supervised fine-tuning (SFT) with digit-level partial-product reasoning, and Group Relative Policy Optimization (GRPO). The goal is to improve arithmetic accuracy by allocating more adapter capacity to MLP layers while keeping the base model frozen.

- **Kaggle public accuracy: 97.78%**
- **Validation accuracy: 99.67% (299/300)**
- **Trainable parameters: 964,608** (under the 1 million limit)

## Architecture and training

LoRA adapters are applied across all 24 transformer layers.

| Modules | Rank | Alpha | Trainable parameters |
|---|---:|---:|---:|
| q_proj, k_proj, v_proj, o_proj | 1 | 2 | 135,168 |
| gate_proj, up_proj, down_proj | 2 | 4 | 829,440 |
| Total | | | 964,608 |

Approximately 86% of trainable parameters are allocated to MLP modules. LoRA dropout is 0.05, with no trainable bias.

**SFT:** Intermediate arithmetic traces are programmatically derived from the original 1,800 training questions, including digit-level carry handling and partial products. No new questions or external datasets are introduced. SFT uses a 30-epoch cosine learning-rate schedule and automatically stops after epoch 12. Checkpoints at epochs 2, 4, 8 and 12 are evaluated; the best validation checkpoint initializes GRPO.

**GRPO:** Rewards are 1.0 for a correct formatted answer, 0.1 for an incorrect formatted answer and 0.0 for an invalid or missing answer. Failed training questions are eligible for extra sampling, but none were found in this run. GRPO runs for 600 steps, saving checkpoints every 100 steps. Checkpoint selection uses validation accuracy, with the earliest checkpoint selected in a tie.

| Setting | Value |
|---|---|
| Train / validation / test questions | 1,800 / 300 / 600 |
| Seed | 42 |
| SFT learning rate | 3e-4 |
| SFT batch size / gradient accumulation | 8 / 2 |
| SFT warmup ratio | 0.05 |
| SFT scheduler | Cosine |
| GRPO learning rate | 5e-6 |
| GRPO generations per group | 8 |
| GRPO temperature / beta | 1.0 / 0.0 |
| Maximum generated tokens | 128 |
| GPU | NVIDIA Tesla T4 |

## Results

| Stage | Overall | Easy | Medium | Hard |
|---|---:|---:|---:|---:|
| Frozen base (partial-product prompt) | 35.67% | 74% | 31% | 2% |
| SFT epoch 2 | 92.00% | 100% | 89% | 87% |
| SFT epoch 4 | 97.67% | 100% | 98% | 95% |
| SFT epoch 8 | 99.00% | 100% | 97% | 100% |
| SFT epoch 12 (selected) | 99.67% | 100% | 99% | 100% |
| GRPO step 100 (selected) | **99.67%** | **100%** | **99%** | **100%** |

All six GRPO checkpoints achieved 99.67% validation accuracy. The final model achieved 100% on multiplication-subtraction validation questions and generated all 600 test predictions without invalid outputs. Its public Kaggle score was **97.78%**; private accuracy is unknown.

| Approach | Validation | Kaggle public |
|---|---:|---:|
| Distributed LoRA + digit-level SFT + GRPO | 94.00% | 93.33% |
| MLP-focused LoRA + answer-only SFT + GRPO | 61.33% | 62.22% |
| Distributed LoRA + partial-product SFT + GRPO | 99.00% | 96.67% |
| MLP-focused LoRA + partial-product SFT + GRPO | **99.67%** | **97.78%** |

| Stage | Training time | Peak allocated GPU memory |
|---|---:|---:|
| SFT | 29m 37s | 4.12 GiB |
| GRPO | 52m 29s | 1.35 GiB |
| Total | 1h 22m 7s | — |

Times exclude separate checkpoint evaluation and inference.

### Observations

GRPO exhibited reward saturation: 0 of 600 recorded groups had mixed rewards. The selected SFT and final GRPO adapter weight files are byte-for-byte identical. GRPO was executed but did not improve the model.

The only validation error was `27 * 7`: the model predicted `199` instead of `189`, despite producing correct intermediate digits and carries. The results suggest that structured arithmetic supervision and targeted LoRA allocation are useful, although differences in training configurations prevent attributing all improvements to one factor.

## Repository files

- `Arithmetic_MLP_PartialProducts.ipynb` — executed Colab notebook with training, evaluation, plots and inference.
- `mlp_bundle/` — saved adapters, source code, configurations, predictions and training logs.
- `README.md` — experiment documentation.

The main contents of `mlp_bundle/` are listed below (paths are relative to that folder):

| Path | Contents |
|---|---|
| `final/adapter/` | Final LoRA weights and tokenizer |
| `final/train.py`, `final/infer.py` | Training and inference scripts |
| `final/common.py`, `final/reward.py`, `final/traces.py`, `final/baseline.py` | Supporting utilities |
| `final/requirements.txt`, `final/config.json` | Dependencies and configuration |
| `final/submission.csv` | Exact Kaggle submission |
| `final/validation_predictions.json` | Validation predictions |
| `sft/` | Best SFT adapter, scores, history and loss plot |
| `grpo/` | Checkpoint scores, history and reward plot |
| `original_baseline/` | Earlier baseline results |
| `REPRODUCE.txt` | Reproduction commands |

Original datasets, full base-model weights and intermediate optimizer checkpoints are not included.

## Reproduction

### Google Colab

Open the notebook, select a GPU runtime, mount Google Drive and provide the official Project 2 starter kit. Run the cells sequentially using the following configuration (enable derived traces only with instructor approval):

```python
ALLOW_DERIVED_TRACES = True
ARCH = 'mlp'
SFT_EPOCHS = 30
WEAK_WEIGHT = 1
GRPO_STEPS = 600
GENERATE_TEST_SUBMISSION = True
```

SFT automatically stops at epoch 12.

### Python scripts

From the repository root, navigate to the uploaded folder and install dependencies in a CUDA-enabled PyTorch environment:

```bash
cd mlp_bundle/final
pip install -r requirements.txt
```

Place the official project CSV files in the working directory. To reproduce training, subject to permission for derived traces:

```bash
python train.py --output NEW_RUN --arch mlp --epochs 30 --weak-weight 1 --grpo-steps 600 --trace
```

To generate predictions using the saved adapter without retraining:

```bash
python infer.py --final . --data test.csv --sample sample_submission.csv --output submission.csv
```

Inference uses one greedy completion per question, a fixed prompt, a maximum of 128 new tokens and a fixed `FINAL:` answer parser. No arithmetic solver, external model, ensemble or multiple-completion voting is used. Validation and test questions are not used for training.

## Acknowledgments

This experiment uses Qwen2.5-0.5B-Instruct, Hugging Face Transformers, PEFT, TRL and the official NYU Project 2 starter kit. OpenAI ChatGPT was used for implementation assistance, architecture exploration, debugging and documentation.
