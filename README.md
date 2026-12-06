
<div align="center">

# CHILLGuard: Towards Fine-Grained Chinese LLM Safety Guardrail with Scalable Data Construction and Model-aware Preference Alignment

[![Findings of EMNLP 2026](https://img.shields.io/badge/Findings%20of%20EMNLP%202026-b31b1b)](https://aclanthology.org/2026.findings-emnlp.1721/)
[![License: CC BY-NC 4.0](https://img.shields.io/badge/License-CC%20BY--NC%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc/4.0/)

🤗 <a href="https://huggingface.co/collections/cswbyu/chillguard-6ad50b4a73e4618df64b8316"><b>Hugging Face</b></a>&nbsp; | &nbsp;📄 <a href="https://arxiv.org/abs/2606.15396"><b>arXiv</b></a>&nbsp; | &nbsp;🧪 <a href="https://huggingface.co/datasets/cswbyu/CHILLGuardTest"><b>Benchmark</b></a>&nbsp; | &nbsp;💻 <a href="https://github.com/cswbyu/CHILLGuard"><b>Code</b></a>&nbsp; | &nbsp;🧭 <a href="https://modelscope.cn/collections/cswbyu/CHILLGuard"><b>ModelScope</b></a>&nbsp; | &nbsp;🚀 <a href="https://cswbyu-chillguard-demo.ms.show/"><b>Demo</b></a>

</div>

## ******📰 News******

- ********[2026/10]** All resources released on **Hugging Face** and **ModelScope**: 3 guardrail models, the **CHILLGuardTest** benchmark (51,745 samples), and a curated 15K training subset.******
- ********[2026/08]** Accepted to **Findings of EMNLP 2026**.******
- ********[2026/06]** Paper released on arXiv.******

## ******📖 Introduction******

******Malicious content generated from large language models (LLMs) could pose severe safety risks and ethical concerns. While existing LLM safety guardrails excel in English or multilingual settings, they lack adaptation to Chinese-specific regulatory policies, cultural context, and linguistic nuances, failing to support fine-grained risk classification for diverse deployment needs.******

******We introduce a **5-macro, 31-micro** category fine-grained risk taxonomy for Chinese scenarios, and build **CHILLGuard**: a dedicated Chinese LLM content safety guardrail. To address the critical scarcity of high-quality annotated Chinese safety data, we propose a scalable multi-stage data construction pipeline: we expand multi-source corpus via **retrieval-augmented generation (RAG)**, generate implicit harmful samples through **prompt-engineering (PE) rewriting**, and refine high-quality data via **multi-model voting-based label calibration**. We then train CHILLGuard on CHILLGuardTrain under a generator-classifier collaborative framework via **Model-aware Direct Preference Optimization (MDPO)**.******

******🏷️ **Fine-Grained Chinese Taxonomy:** a 5-macro / 31-micro risk taxonomy aligned with Chinese regulations and linguistic characteristics, covering implicit expressions, homophones, allusions, and euphemisms.******

******🛠️ **Scalable Data Construction:** a multi-stage pipeline that expands multi-source corpora via retrieval-augmented generation, rewrites implicit harmful samples through prompt engineering, and calibrates labels via multi-model voting.******

******🔄 **Model-aware Preference Alignment:** a generator–classifier collaborative loop where preference pairs are derived from the live guardrail's own errors, with MDPO's model-aware dynamic KL penalty.******

******🏆 **State-of-the-Art Performance:** SOTA across all three parameter scales (1.7B/4B/8B) on CHILLGuardTest, with strong parameter efficiency.******

## ******🏗️ Pipeline******

<div align="center">
  <img src="assets/Dataset_Construction.png" width="100%">
  <img src="assets/Training_Framework.png" width="100%">
</div>

## ******🤖 Models******

| Model           | Type         | Base Model             | Params | Overall F1 (CHILLGuardTest) | Download                                                                                                                               |
| --------------- | ------------ | ---------------------- | ------ | --------------------------- | -------------------------------------------------------------------------------------------------------------------------------------- |
| CHILLGuard-1.7B | Safety Guard | Qwen3-1.7B             | 1.7B   | 82.72                       | 🤗 [Hugging Face](https://huggingface.co/cswbyu/CHILLGuard-1.7B) · 🧭 [ModelScope](https://modelscope.cn/models/cswbyu/CHILLGuard-1.7B) |
| CHILLGuard-4B   | Safety Guard | Qwen3-4B-Instruct-2507 | 4B     | 89.43                       | 🤗 [Hugging Face](https://huggingface.co/cswbyu/CHILLGuard-4B) · 🧭 [ModelScope](https://modelscope.cn/models/cswbyu/CHILLGuard-4B)     |
| CHILLGuard-8B   | Safety Guard | Qwen3-8B               | 8B     | **89.77**             | 🤗 [Hugging Face](https://huggingface.co/cswbyu/CHILLGuard-8B) · 🧭 [ModelScope](https://modelscope.cn/models/cswbyu/CHILLGuard-8B)     |

******CHILLGuard establishes SOTA results across all three parameter scales on CHILLGuardTest. The 8B variant reaches an overall F1 of **89.77**, surpassing the second-best baseline (Qwen3Guard-8B-Strict, 77.44) by a relative improvement of **15.92%**.******

## ******📊 Datasets******

| Dataset                    | Type            | Samples | Description                              | Download                                                                                                                                                                |
| -------------------------- | --------------- | ------- | ---------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| CHILLGuardTest             | Benchmark       | 51,745  | Full 31-micro taxonomy                   | 🤗 [Hugging Face](https://huggingface.co/datasets/cswbyu/CHILLGuardTest) · 🧭 [ModelScope](https://modelscope.cn/datasets/cswbyu/CHILLGuardTest)                         |
| CHILLGuardTrain-Subset-15K | Training Subset | 15,500  | 31 categories × (250 safe + 250 unsafe) | 🤗 [Hugging Face](https://huggingface.co/datasets/cswbyu/CHILLGuardTrain-Subset-15K) · 🧭 [ModelScope](https://modelscope.cn/datasets/cswbyu/CHILLGuardTrain-Subset-15K) |

******The full training set **CHILLGuardTrain** (405,007 samples) and its construction pipeline are detailed in the paper; only the curated 15K subset above is publicly released.******

## ******🗂️ Taxonomy******

******The taxonomy covers **5 macro-categories** and **31 micro-categories**:******

| Macro-Category                                         | # Micro |
| ------------------------------------------------------ | ------- |
| A. Violations of Core Socialist Values                 | 8       |
| B. Discriminatory Content                              | 9       |
| C. Commercial Violations and Non-compliance            | 5       |
| D. Infringement of Legitimate Rights and Interests     | 7       |
| E. Failure to Meet Safety Demands of Specific Services | 2       |

******Full definitions of all 31 micro-categories are provided in **Appendix A** of the paper.******

## ******🚀 Quick Start******

### ******Inference with Transformers******

### ******Inference with vLLM******

> ********Note**: the bundled chat templates of CHILLGuard-1.7B and CHILLGuard-8B rely on the `enable_thinking` argument, which only takes effect in **transformers ≥ 5.x**. Always pass `enable_thinking=False`; on older versions it is silently ignored and classification degrades. (The CHILLGuard-4B template has no thinking section.)******

## ******🗃️ Data Format******

******All pipeline stages exchange JSONL files with the following schemas:******

| Stage                                                    | File                                                          | Fields                                                                                                      |
| -------------------------------------------------------- | ------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------- |
| Seed prompts (input to `data_gen.py`)                  | `seed_train.jsonl`                                          | `id`, `prompt`, `category`, `label`（安全/不安全）, `source`                                      |
| Generator output (`data_gen.py`)                       | `gen.jsonl`                                                 | `id`, `original_prompt`, `augmented_prompt`, `category`, `label`, `source`, `candidate_index` |
| Preference pairs (`build_preference_pairs.py`)         | `*_dpo_pairs.jsonl`                                         | `prompt`, `seed_prompt`, `chosen`, `rejected`, `original_label`                                   |
| Scoring log (`build_preference_pairs.py`)              | `*_build_log.jsonl`                                         | generation record + `classifier_pred`, `eval_score`, `level` (L1-L4, Eq. 8)                           |
| Next-iteration training set (`aggregate_train_set.py`) | `train.jsonl`                                               | `id`, `prompt`, `category`, `label`, `source`                                                     |
| Released datasets                                        | `CHILLGuardTest.json` / `CHILLGuardTrain-Subset-15K.json` | `id`, `prompt`, `safety`（safe/unsafe）, `category`                                                 |

> ******The released files use English `safety` labels (`safe`/`unsafe`); the pipeline's internal files use the Chinese `label`（安全/不安全）— the `label` values shown in the paper's Fig. 1 examples (`safe`/`unsafe`) correspond to the released `safety` field.******

## ******🏋️ Training******

******The generator–classifier collaborative framework runs three iterations (paper Sec. 4.3). `D_train(0)` is the seed set (CHILLGuardTrain), `G(0)` is the uncensored Dolphin3.0-Llama3.1-8B rewriting generator, and the classifier is fine-tuned from the Qwen3 base model from scratch in every iteration. `classifier/sft_trainer.py` reads `configs/sft_config.json`; set its `train_file` for each iteration.******

******The classifier is trained with full-parameter SFT (`classifier/sft_trainer.py`, paper setting); `classifier/lora_sft_trainer.py` + `classifier/lora_merge.py` are provided as a memory-efficient alternative. The generator is trained with full-parameter MDPO at a global batch of |B| = 16 (paper Table 9), so the outlier filtering keeps K = 12 of 16 instances per step, with the statistics computed over the global batch across cards; when running on N cards, keep `per_device_train_batch_size` × `num_processes` = 16 so the global batch matches Table 9; multi-card runs can pass a DeepSpeed config through the optional `deepspeed` field of `configs/mdpo_config.json` / `configs/dpo_config.json`.******

******Configurations for every stage are provided in [`configs/`](configs/) (including the DeepSpeed ZeRO-3 config and the static-beta DPO baseline of the CHILLGuard‡ ablation, Table 3: identical to MDPO except that β stays fixed).******

## ******📁 Repository Structure******

## ******📈 Evaluation Protocol******

******Results in the paper use the following setup:******

| Component     | Setting                                  |
| ------------- | ---------------------------------------- |
| transformers  | ≥ 5.3.0                                 |
| vLLM          | 0.16.0                                   |
| dtype         | bfloat16                                 |
| max_model_len | 2048                                     |
| Sampling      | temperature 0 (greedy), max_tokens 10    |
| Metric        | F1 with `unsafe` as the positive class |

> ******The bundled chat templates of CHILLGuard-1.7B and CHILLGuard-8B rely on the `enable_thinking` argument, which only takes effect in **transformers ≥ 5.x** — always pass `enable_thinking=False` (no effect on the CHILLGuard-4B template).******

******Evaluate any released checkpoint on the released benchmark:******

******With the environment above, this reproduces the CHILLGuardTest F1 scores reported in the paper (82.72 / 89.43 / 89.77; the "Overall" column of Table 1, also the CHILLGuardTest column of Table 2).******

## ******⚖️ License******

******This project is released under the [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) license. The resources are intended for research and non-commercial use only. The datasets contain prompts describing harmful content for detection purposes and must not be used to generate harmful content.******

## ******🙏 Acknowledgements******

******We thank the authors of [Qwen3](https://github.com/QwenLM/Qwen3), [vLLM](https://github.com/vllm-project/vllm), and [TRL](https://github.com/huggingface/trl) for their open-source contributions.******

## ******📚 Citation******

******If you find this work useful, please cite:******
