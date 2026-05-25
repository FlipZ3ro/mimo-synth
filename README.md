# MiMo-Synth: Open Synthetic Training-Data Pipeline

> A production-grade synthetic-data generator powered by **Xiaomi MiMo** — generate, verify, deduplicate, and ship instruction / code / conversational datasets straight to HuggingFace Hub.

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![HF datasets](https://img.shields.io/badge/HF%20Hub-datasets-orange.svg)](https://huggingface.co/datasets)

Synthetic data is the highest-leverage way to scale model post-training. MiMo-Synth turns the MiMo Open Platform into a controllable, auditable, and **reproducible** data factory: it generates at scale with `mimo-v2.5`, critiques each sample with the deeper `mimo-v2.5-pro`, filters by automated rubrics, and exports a HuggingFace-ready Arrow dataset with full provenance metadata.

## Why MiMo

- **Two-tier model routing** — fast generation on `mimo-v2.5`, deep critique on `mimo-v2.5-pro`.
- **Function calling** for structured output — typed sample schemas validated at the API layer.
- **Prompt caching** — the ~200 token system prompt is cached server-side, dropping cost by ~75% on bulk runs.

## Features

- Three batteries-included **recipes**: `instruct`, `code`, `conversation`.
- Plug-in **scorers** — Likert rubric, n-gram dedup, off-topic detector.
- Streaming **JSONL → Arrow** writer; resumable jobs.
- HF Hub one-shot publish (`mimo_synth.publish --repo <user>/<dataset>`).
- Provenance: every sample records model, temperature, generator + verifier traces.

## Quick start

```bash
git clone https://github.com/FlipZ3ro/mimo-synth
cd mimo-synth
pip install -e .
cp .env.example .env  # add MIMO_API_KEY
python examples/gen_instruct_100.py     # generates + verifies 100 samples
```

Bulk run:

```bash
python -m mimo_synth.cli generate \
  --recipe instruct \
  --n 10000 \
  --workers 8 \
  --out runs/instruct-10k
```

Publish to HF:

```bash
python -m mimo_synth.cli publish \
  --in runs/instruct-10k \
  --repo FlipZ3ro/mimo-synth-instruct-10k
```

## Pipeline

```
       seed prompts
            ▼
   ┌────────────────────┐
   │  Generator         │  mimo-v2.5 — fast, batched
   └────────┬───────────┘
            │ raw sample
            ▼
   ┌────────────────────┐
   │  Verifier          │  mimo-v2.5-pro — Likert 1–5 + reason
   └────────┬───────────┘
            │ scored sample
            ▼
   ┌────────────────────┐
   │  Filter + dedupe   │  rubric thresh, MinHash LSH, off-topic
   └────────┬───────────┘
            ▼
       arrow dataset
            │
            ▼
       HuggingFace Hub
```

## Recipes

| Recipe        | Sample schema                                  | Default size | Notes                              |
|---------------|------------------------------------------------|--------------|------------------------------------|
| `instruct`    | `{instruction, input, output}`                 | 10K          | Self-instruct style                |
| `code`        | `{problem, solution, tests, language}`         | 5K           | Auto-runs tests to gate samples    |
| `conversation`| `{turns:[{role, content}], topic, persona}`    | 5K           | 4–8 turn dialogues, persona-driven |

## Roadmap

- [x] Two-tier generator + verifier
- [x] Three recipes (instruct, code, conversation)
- [x] HF Hub publisher
- [ ] Auto-bench: run released datasets through `lm-evaluation-harness`
- [ ] Reasoning-chain distillation (`mimo-v2.5-pro` traces → training labels)
- [ ] Multilingual variants (zh, id, en)

## Token economics

A 10K-sample `instruct` run with `mimo-v2.5` (gen) + `mimo-v2.5-pro` (verify) typically costs **~14M tokens** (1K tok gen + 400 tok verify per sample × 10K). A full release-quality 1M-sample dataset is **~1.4B tokens**.

## License

MIT — see [LICENSE](LICENSE).
