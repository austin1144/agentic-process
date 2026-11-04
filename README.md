# Agentic AI Lab

A three-week, hands-on path from RAG to production agents, built around 25 common
LLM-engineering interview questions. You build one system, a support agent for a
fictional B2B car-auction platform ("LaneMarket"), and each lab adds a production
capability. Each capability maps to one or more of the questions.

> "Do not memorize answers. Talk through the trade-offs out loud."
> Each lab ends with exercises that make you *measure* a trade-off, so your interview
> answer is "I tried X, it moved metric Y by Z, at cost W", not something you recited.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # add your ANTHROPIC_API_KEY
pytest -q                     # 23 offline tests, no key needed
```

Optional: `pip install sentence-transformers` gives you real embeddings and a cross-encoder
reranker. Without it, dense retrieval falls back to TF-IDF+SVD so everything still runs.

Models are set in `.env` (defaults: `claude-haiku-5-5` cheap, `claude-sonnet-5-5` smart/judge).
Prices live in `lab/config.py`; check the pricing page and update them, since every cost number
the labs print depends on that table.

## The 3-week plan (~10-12 h/week)

| Day | Lab | Questions | Build / measure |
|---|---|---|---|
| **Week 1: Retrieval and cost** ||||
| 1-2 | `labs/w1_01_retrieval.py` | Q1, Q3, Q4 | 3 chunkers x 4 search modes; BM25 by hand; RRF |
| 3-4 | `labs/w1_02_rerank_and_debug.py` | Q2, Q5 | reranker A/B with bootstrap; failure buckets |
| 5-6 | `labs/w1_03_cost_latency.py` | Q6, Q7, Q8, Q9 | prompt caching, TTFT, semantic cache, router |
| 7 | Mock interview | Q1-Q9 | talk through each in 3 min, no notes |
| **Week 2: Agents and quality** ||||
| 8-9 | `labs/w2_04_agent.py` | Q10, Q11, Q12, Q23 | tool loop, loop guard, memory, traces |
| 10-11 | `labs/w2_05_reliability.py` | Q13, Q14 | 3 ways to get JSON; hallucination detectors |
| 12-13 | `labs/w2_06_evals.py` | Q15, Q16 | judge calibration (kappa), eval suite, baseline gate |
| 14 | Mock interview | Q10-Q16 | |
| **Week 3: Safety, customization, production** ||||
| 15-16 | `labs/w3_07_security.py` | Q17, Q18 | injection attack vs taint policy; PII vault |
| 17 | `lab/finetune/lora_train.py` + GUIDE Q19 | Q19, Q20 | decision memo; LoRA run on Azure ML GPU (optional) |
| 18-19 | `labs/w3_08_ops.py`, `lab/serving/sse_app.py` | Q21-Q25 | canary + rollback, SSE w/ resume, capacity math |
| 20-21 | Capstone + full mock | all | see below |

Run a lab: `python -m labs.w1_01_retrieval` (from the repo root). Labs that work without an
API key accept `--offline`.

## Repo map

```
lab/
  llm.py                 instrumented Claude client: ledger ($, tokens, cache, TTFT), streaming, JSON schema, MockLLM
  config.py              models + price table
  data.py                synthetic corpus (contract, FAQ, condition reports) + retrieval eval set
  rag.py                 RAG pipeline with trace + failure diagnosis
  retrieval/             chunking, bm25, dense, hybrid (RRF/weighted), rerank, metrics (+bootstrap)
  cost/                  semantic_cache (scoped, TTL, hit/false-hit rates), router (rules/classifier/cascade)
  agents/                tools (strict schemas, timeouts, errors-as-results), agent loop (budgets, loop guard,
                         policy), memory (facts/episodes/compaction), domain_tools
  reliability/           json_output (native / tool / repair), hallucination (citations, numbers, claims)
  evals/                 suite (assertions, per-category, baseline gate), judge (rubric, pairwise swap, kappa)
  security/              injection (spotlight, taint, policy), pii (typed reversible redaction)
  ops/                   tracing (OTel-shaped spans), prompt_registry (versions, canary, rollback)
  serving/               sse_app (FastAPI SSE, disconnect, resume), capacity (KV-cache and traffic math)
  finetune/lora_train.py PEFT/TRL LoRA script with the judgment calls documented
labs/                    the runnable exercises, one per block of questions
interview/GUIDE.md       per-question talk tracks, trade-offs, numbers, pitfalls
tests/                   offline tests (MockLLM)
```

## Capstone (week 3)

Swap the synthetic corpus for something real from your own work (non-sensitive docs, or
redacted tickets) and produce a one-page "launch review" with:
retrieval recall@k by query type, judge-calibrated eval pass rate by category, cost per
conversation and p95 latency before and after your cost levers, attack success rate on 20
injection cases, and a rollout plan with guard metrics. That page is your answer to Q25,
and also the kind of evidence a GO/NO-GO decision needs.

## How to practise the questions

1. Pick a question from `interview/GUIDE.md`. Close the file.
2. Talk for 3-5 minutes out loud (record yourself): clarify, propose, trade-offs, how you'd measure.
3. Open the guide, compare, then open the referenced lab and run the exercise you were vague on.
4. Ask Claude to play interviewer: "Grill me on Q11, push back on every trade-off."
