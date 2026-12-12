<h1 align="center">Customer Support LLM Fine-Tuning (QLoRA)</h1>
<h3 align="center">One fine-tuned Qwen3-8B adapter for ticket intent, priority and reply drafting, with a rigorous before/after evaluation</h3>

<p align="center">
  <img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT">
  <img src="https://img.shields.io/badge/base%20model-Qwen3--8B-6f42c1.svg" alt="Qwen3-8B">
  <img src="https://img.shields.io/badge/fine--tuning-QLoRA%20%2F%20PEFT-1c3c3c.svg" alt="QLoRA / PEFT">
  <img src="https://img.shields.io/badge/API-FastAPI-009688.svg" alt="FastAPI">
  <img src="https://img.shields.io/badge/container-Docker-2496ED.svg" alt="Docker">
  <img src="https://img.shields.io/badge/trained%20on-8%20GB%20GPU-76B900.svg" alt="8 GB GPU">
</p>

<p align="center">
  <a href="https://customer-support-llm-finetuning-qlora.onrender.com/"><b>Live Demo</b></a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#results">Results</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#evaluation-design">Evaluation</a> ·
  <a href="#limitations">Limitations</a>
</p>

**A customer writes a ticket. One fine-tuned model returns the intent, a priority level with a reason, and a draft reply that keeps placeholders like `{{Order Number}}` intact.**

> _Hosted on a free tier: the first request after idle can take about a minute to wake the server._

## Table of contents

- [Overview](#overview)
- [Results](#results)
- [Architecture](#architecture)
- [How the model is trained](#how-the-model-is-trained)
- [Evaluation design](#evaluation-design)
- [Quick start](#quick-start)
- [API](#api)
- [Project layout](#project-layout)
- [Limitations](#limitations)
- [Credits](#credits) · [Author](#author) · [License](#license)

---

## Overview

A prompted base model knows customer support in general, but it struggles with three things a production triage system needs:

1. **A strict output contract.** Return exactly one of 27 intent labels, with no extra prose.
2. **A consistent priority policy.** Apply the same severity rules to every ticket instead of inventing a scale per ticket.
3. **Safe replies.** Keep `{{Order Number}}`-style placeholders instead of hallucinating order details.

This project bakes those behaviors into a single QLoRA adapter and measures the change against the untuned base model on tickets it never saw during training.

| Task | Model output | Share of training data |
| --- | --- | --- |
| Intent classification | One label from 27 intents | 40% |
| Priority scoring | `priority: <level>` plus a one-sentence reason | 20% |
| Reply drafting | Full reply with placeholders preserved | 40% |

## Results

Measured on 216 held-out tickets (8 per intent). Run on an RTX 3060 Ti (8 GB) with plain LoRA, using free metrics only and no paid APIs. Full numbers are in [`results/eval_report.md`](results/eval_report.md).

| Metric | Base Qwen3-8B | Fine-tuned |
| --- | --- | --- |
| Intent accuracy (27 classes) | 80.1% | **96.3%** |
| Intent macro-F1 | 0.782 | **0.963** |
| Priority accuracy | 37.5% | **63.9%** |
| Reply ROUGE-L vs reference | 0.230 | **0.352** |
| Reply token-F1 vs reference | 0.395 | **0.502** |
| Placeholder fidelity | 60.2% | **85.2%** |
| MMLU-lite (capability regression check) | 91.7% | 91.7% |
| Mean latency per ticket | 12.19 s | 14.44 s |
| Cost per 1k tickets (RTX 4090 at $0.44/hr) | $1.49 | $1.77 |

The fine-tuned model wins every task metric while MMLU-lite stays flat, so the adapter changed behavior without hurting general capability. The fine-tuned model is slightly slower and costlier per ticket because it was measured on the same shared GPU as the base model; latency is an upper bound.

**Where it still fails.** The remaining errors sit where the label space genuinely overlaps. The top confusion is `track_refund` predicted as `check_refund_policy` (2 of 8 tickets), because a ticket that does not say a refund was already started reads like a policy question. `set_up_shipping_address` and `change_shipping_address` are confused for a similar reason: the right label depends on account state that the ticket text does not contain.

## Architecture

### End-to-end pipeline

```mermaid
flowchart LR
    subgraph DATA["1 · Data"]
        direction TB
        A["Bitext support dataset<br/>27 intents"] --> B["prepare_data.py<br/>dedup · length filter · class balance"]
        B --> C["1,215 training examples<br/>3 task formats"]
        B --> D["216 held-out tickets<br/>8 per intent"]
    end

    subgraph TRAIN["2 · Training"]
        direction TB
        E["QLoRA fine-tuning<br/>Qwen3-8B · 4-bit NF4 · r=16"]
        F[("LoRA adapter")]
        E --> F
    end

    subgraph EVAL["3 · Evaluation"]
        direction TB
        G["run_eval.py"]
        H["Base Qwen3-8B"]
        I["Report<br/>accuracy · F1 · ROUGE-L<br/>MMLU-lite · cost"]
        H --> G
        G --> I
    end

    subgraph SERVE["4 · Serving"]
        direction TB
        J["Merge adapter<br/>GGUF q4_k_m"] --> K["Ollama"]
        K --> L["FastAPI /triage"]
        L --> M["Gradio / web demo"]
    end

    C --> E
    F --> G
    D --> G
    F --> J
```

### Request flow at inference time

```mermaid
flowchart LR
    U["Support ticket"] --> API["FastAPI<br/>POST /triage"]
    API --> P["Prompt builder<br/>shared system prompt"]
    P --> M["Fine-tuned Qwen3-8B<br/>base model + LoRA adapter"]
    M --> I["Intent<br/>1 of 27 labels"]
    M --> R["Draft reply<br/>placeholders preserved"]
    I --> PR["Priority policy<br/>base level per intent<br/>+ urgency bump"]
    PR --> OUT["JSON response<br/>intent · priority · reason · reply"]
    R --> OUT
```

## How the model is trained

| Setting | Value |
| --- | --- |
| Base model | `unsloth/Qwen3-8B-bnb-4bit` (ungated, so no access request is needed) |
| Method | QLoRA: 4-bit NF4 quantization, LoRA rank 16, alpha 16, all linear layers |
| Optimizer settings | Learning rate 2e-4, 2 epochs, batch size 1 with gradient accumulation 16 |
| Loss | Completions only (the prompt is masked explicitly), with early stopping on validation loss |
| Memory | Gradient checkpointing; fits an 8 GB GPU |
| Data | 1,215 curated examples from the Bitext customer-support dataset, class-balanced |

**A note on DoRA.** The config supports DoRA and it trains correctly. On 4-bit quantized weights, though, DoRA dequantizes the full base weight on every forward pass: about 14 minutes per optimizer step against 1 to 2 minutes for plain LoRA on the same GPU. The shipped run therefore uses plain LoRA (`--no-dora`).

**Priority labels are rule-derived.** `src/tickettriage/priority.py` assigns a base priority per intent and raises it one level when the ticket contains urgency language. These are deterministic, documented labels, not human annotations. Priority accuracy measures agreement with that policy.

## Evaluation design

- **Held-out test set.** 216 tickets are split off before training examples are built, and a test guards against leakage.
- **Intent.** Accuracy, macro-F1, per-class F1 and a confusion matrix.
- **Reply quality.** ROUGE-L and token-F1 against the reference reply, plus placeholder fidelity. A single reference is a blunt instrument, but it is free, deterministic and fair as a relative signal between two models on identical tickets.
- **LLM judge (optional).** `scripts/run_eval.py --judge` adds a blind LLM rubric. It needs a paid API key, is off by default, and no number in this README depends on it.
- **Capability regression.** MMLU-lite (24 bundled questions) acts as a smoke alarm for format collapse or catastrophic forgetting. It is not a benchmark.
- **Cost.** Both models are 8B on the same hardware, so cost per ticket is latency multiplied by the GPU rate.

## Quick start

**Prerequisites:** Python 3.11+, a GPU with at least 8 GB of VRAM for training, and optionally [Ollama](https://ollama.com) for local serving.

```bash
git clone https://github.com/Mymudh/customer-support-llm-finetuning-qlora.git
cd customer-support-llm-finetuning-qlora
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e .
```

**1. Data** (already committed in `data/`; regenerate with):

```bash
python scripts/prepare_data.py
```

**2. Train and evaluate**

```bash
python scripts/train.py --no-dora
python scripts/run_eval.py --base "hf:unsloth/Qwen3-8B-bnb-4bit" \
    --finetuned "hf:unsloth/Qwen3-8B-bnb-4bit@models/tickettriage-lora"
```

On a busy Windows desktop, `scripts/local_supervisor.ps1` waits for free VRAM and runs both steps. To use a rented GPU, `bash scripts/runpod_run.sh` runs the whole pipeline unattended.

**3. Serve locally**

```bash
python scripts/export_gguf.py
ollama create tickettriage -f models/gguf/Modelfile
TRIAGE_BACKEND="ollama:tickettriage" uvicorn tickettriage.api:app
```

**4. Docker**

```bash
docker build -t ticket-triage .
docker run -p 8000:8000 ticket-triage
```

## API

```bash
curl -X POST localhost:8000/triage -H 'Content-Type: application/json' \
     -d '{"ticket": "I was charged twice and I am furious"}'
```

```jsonc
{
  "intent": "payment_issue",
  "priority": "urgent",
  "priority_reason": "...",
  "draft_reply": "..."
}
```

## Project layout

```
scripts/
  prepare_data.py     Bitext 27k to 1,215 curated examples (dedup, length filter,
                      class balance) plus 216 held-out test tickets
  train.py            QLoRA training with completions-only loss and early stopping
  run_eval.py         Before/after evaluation: metrics, latency, cost, MMLU-lite
  export_gguf.py      Merge adapter, export GGUF q4_k_m, write Ollama Modelfile
  runpod_run.sh       Unattended train + eval on a rented GPU
  local_supervisor.ps1  Wait for free VRAM, then train + eval (Windows)
src/tickettriage/
  prompts.py          Shared system prompt and task templates
  priority.py         Rule-based priority policy
  inference.py        Model backends (Hugging Face, Ollama)
  api.py              FastAPI service
  eval/               Classification, reply and capability metrics, report writer
app/                  Gradio demo and static showcase page
data/                 train / val / test JSONL
results/              eval_report.md and raw eval_results.json
tests/                Unit tests for metrics, data prep, priority policy and API
```

## Limitations

Stated plainly, because they are the honest next steps:

- **Synthetic, templated data.** Bitext tickets are generated, so these scores are likely easier than real support traffic. Results on real tickets should be measured separately.
- **No classical baseline yet.** A TF-IDF plus linear model on the same 216 tickets would show how much of the gain truly needs an 8B model.
- **Priority is policy agreement, not ground truth.** Labels come from rules, and the model under-applies the urgency bump when urgency is implied rather than stated.
- **Small test set.** At 8 tickets per intent, one ticket moves accuracy by about 0.5 points. Confidence intervals would firm up the headline numbers.
- **Latency is an upper bound.** It was measured with Hugging Face transformers on a shared 8 GB desktop GPU, not an optimized serving stack such as vLLM.
- **MMLU-lite is a smoke test.** 24 questions cannot rule out subtle capability loss.

## Credits

**Original project:** [add the link to the original TicketTriage-LoRA repository here]. The training pipeline, evaluation harness and results come from that project, and its license and copyright notice are kept in [LICENSE](LICENSE).

**Dataset:** [Bitext customer-support LLM chatbot training dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) (CDLA-Sharing-1.0).

## Author

**Mymudh** · [github.com/Mymudh](https://github.com/Mymudh)

## License

Code is MIT. See [LICENSE](LICENSE). The training data keeps its own license, CDLA-Sharing-1.0.
