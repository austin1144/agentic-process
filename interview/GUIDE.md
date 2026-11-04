# Interview Guide: 25 LLM / Agentic AI Questions

How to use this: don't read it first. Answer out loud, then compare. Each entry has
**Clarify** (questions to ask before designing), **Talk track** (a structure, not a script),
**Trade-offs** (where judgment shows), **Numbers** (to sound grounded), **Red flags** (what weak
answers do), and **Lab** (where you proved it to yourself).

A universal frame that works for almost all 25:
1. Clarify the goal, users, scale, and what "good" means (metric).
2. Simplest baseline that could work.
3. Where it breaks, and the one or two upgrades that fix that.
4. How you measure it (offline eval + online signal).
5. Cost, latency, risk, and how you'd roll it out.

---

## Retrieval

### Q1. Design a RAG system for 10M documents
**Clarify:** doc types and languages? update rate (static vs. thousands/day)? query mix (lookups vs. reasoning)? latency SLO? multi-tenant / access control? what's the cost of a wrong answer?
**Talk track:** Ingestion (parse, clean, dedupe, chunk with structure, enrich metadata: tenant, date, doc type, ACL) → index (BM25 + vector, ANN) → query (rewrite/expand, metadata filters, hybrid retrieve top ~50, rerank to ~5) → generate with citations and abstain rule → evaluate and monitor.
**Trade-offs:**
- 10M docs ≈ 50-200M chunks. Index memory dominates: 100M x 768 x 4B ≈ 300 GB float32. Options: int8 / binary quantization + rescoring, smaller embedding dims (Matryoshka), shard by tenant/date.
- HNSW (fast, memory hungry, good recall) vs. IVF-PQ / DiskANN (cheaper, slightly lower recall).
- Pre-filter vs. post-filter on ACLs: post-filter can return zero results; most managed engines support filtered ANN.
- Incremental indexing and deletes (GDPR) matter more than initial build at this scale.
- Embedding model upgrade = full re-embed; version your index and run dual for a while.
**Numbers:** ANN query 5-50 ms; cross-encoder rerank of 50 pairs ~50-150 ms on GPU; LLM generation dominates (seconds).
**Red flags:** jumping to "vector DB" without chunking/metadata/ACLs; no eval plan; ignoring updates and deletes.
**Lab:** w1_01 (exercise 4), `lab/retrieval/dense.py` docstring.

### Q2. Your RAG gives wrong answers. Debug it
**Clarify:** which questions? since when (regression or always)? how was "wrong" detected?
**Talk track:** Collect 30-50 failing examples, then bucket each by the first broken stage:
retrieval miss (gold not in top-50) → ranking miss (in top-50 not top-k) → context miss (in context, answer still wrong) → grounding failure (claims not in sources) → question ambiguous / data itself wrong or stale. Fix the biggest bucket, re-measure, repeat.
**Trade-offs:** Fixes per bucket: retrieval → chunking, hybrid, query rewriting, metadata filters, better embeddings. Ranking → reranker, larger k. Context → prompt, ordering (lost-in-the-middle), fewer but better chunks, bigger model. Grounding → abstain rule, citations, verifier.
**Red flags:** "tweak the prompt" first; changing several things at once; no per-stage metrics.
**Lab:** w1_02 `--rag`, `lab/rag.py::diagnose`.

### Q3. Pick a chunking strategy for legal contracts
**Clarify:** what will users ask (clause lookups, cross-clause reasoning, comparisons across contracts)? scanned PDFs? languages?
**Talk track:** Contracts have structure; use it. Chunk per clause/sub-clause, prepend the hierarchy path ("Section 6 Claims > 6.3") as a contextual header, keep metadata (contract id, party, effective date, clause number). Retrieve small, then expand to parent section if needed (small-to-big). Keep definitions retrievable and consider injecting the definitions section when a defined term appears.
**Trade-offs:** small chunks = precise retrieval, lose context; large = context but diluted embeddings and more tokens. Cross-references ("subject to 4.4") need either link-following or parent expansion. Tables and schedules need their own handling.
**Red flags:** fixed 512-token chunks with no reason; never measuring.
**Lab:** w1_01, `lab/retrieval/chunking.py::clause_aware` (clause chunking took recall@3 from 0.83 to 0.94 on the toy set).

### Q4. BM25 vs dense vs hybrid: when to use each
**Talk track:**
- **BM25:** exact tokens matter (IDs, VINs, SKUs, error codes, names, legal terms), no training, explainable, cheap. Fails on synonyms/paraphrase and cross-lingual.
- **Dense:** paraphrase and semantic similarity, multilingual models handle NL/FR/EN together. Fails on rare tokens and exact IDs, needs an embedding model and ANN index, harder to debug.
- **Hybrid:** real query mixes contain both, so hybrid is the safe default; RRF needs no score calibration, weighted fusion can be tuned per query type.
**Trade-offs:** hybrid = two indexes to maintain; marginal over best single method can be small on homogeneous queries. Show per-query-type recall, not just an average.
**Lab:** w1_01 table ("exact_id" vs "paraphrase" columns).

### Q5. Add a reranker and measure whether it helped
**Talk track:** Retrieve wide (top 30-100), rerank with a cross-encoder or LLM to top 3-5. Measure offline on a labeled set: recall@k, MRR, nDCG, and end-to-end answer accuracy. Use a paired test (bootstrap over queries) because the same queries are evaluated both ways. Then measure p95 latency and $ added. Online: A/B on answer acceptance / thumbs / escalation rate.
**Trade-offs:** reranker only reorders, so it can't fix retrieval misses (check recall@50 first). Cross-encoder ~fast and cheap; LLM reranker better on reasoning queries but adds a model call.
**Red flags:** "it looked better on 5 examples"; reporting average without CI; ignoring latency.
**Lab:** w1_02 (`paired_bootstrap`).

## Cost and latency

### Q6. Reduce LLM cost by 70% without hurting quality
**Clarify:** where does cost come from today? (break down by feature, model, input vs output tokens). What's the quality metric and the acceptable drop?
**Talk track:** Measure first (a ledger per call), then stack levers in ROI order, guarded by an eval suite after each:
1. Prompt caching of stable prefix (system, tools, docs): cached reads ~10% of input price.
2. Model routing: most traffic to the small model (often 3-20x cheaper).
3. Trim tokens: fewer/shorter retrieved chunks, tighter system prompt, cap output length, structured outputs.
4. Semantic/exact caching of repeat questions.
5. Batch API (~50% off) for offline jobs.
6. Fine-tuned small model for a high-volume narrow task.
**Numbers:** routing 70% of traffic to a model 10x cheaper alone cuts ~63%; add caching and you clear 70%.
**Red flags:** cutting cost without an eval; only "use a smaller model".
**Lab:** w1_03, `lab/llm.py::Ledger`.

### Q7. Cut first-token latency for a chat app
**Talk track:** TTFT = network + queueing + prefill (∝ input tokens) + any sequential pre-steps (auth, retrieval, routing, guardrails). Levers: stream; prompt caching (prefill of cached prefix skipped); shorter prompts; smaller/faster model for the first response; run retrieval/guardrails in parallel, not in series; region close to users; keep connections warm; for agents, stream intermediate status ("Looking up lot LM-24003...").
**Trade-offs:** streaming complicates output guardrails (moderate incrementally or buffer the first sentence). Smaller model may hurt quality, so route.
**Numbers:** know your p50 vs p95; TTFT target for chat ~<1 s feels instant.
**Lab:** w1_03 `demo_ttft`, `demo_prompt_caching`.

### Q8. Design a semantic cache with hit-rate tracking
**Talk track:** Normalize → exact-hash lookup → embedding lookup in a scoped partition (tenant, model, prompt version, locale) → if similarity ≥ threshold, serve; else call LLM and write. Track: hit rate (exact vs semantic), similarity distribution, false-hit rate from sampled audits (human or judge), savings in $ and latency, staleness.
**Trade-offs:** threshold is precision vs. hit rate; negations and numbers break embeddings ("under 150k km" vs "over 150k km" scored 0.98 in the lab: a confident wrong answer). Don't cache personalised, time-sensitive or tool-using answers without those inputs in the key. Invalidate on prompt/model/doc changes; TTL by data volatility.
**Red flags:** global cache across tenants; no false-hit measurement.
**Lab:** w1_03 `--offline`, `lab/cost/semantic_cache.py`.

### Q9. Route requests between a cheap model and a smart model
**Talk track:** Options: rules (length, intent, keywords), a learned classifier (label traffic offline by comparing cheap vs smart outputs with a judge, then train a light classifier on embeddings), or cascade (cheap first, verify/confidence, escalate). Measure % routed cheap, quality per route vs always-smart, escalation rate, blended $/request, latency.
**Trade-offs:** classifier adds latency (keep <10 ms by not using an LLM for it at scale); cascade pays twice on escalations and LLM self-confidence is poorly calibrated, so prefer an external check (schema valid, retrieval score, verifier). Route conservatively for high-risk intents.
**Lab:** w1_03 `demo_router`, `lab/cost/router.py`.

## Agents

### Q10. Build an agent that uses tools reliably
**Talk track:** Reliability lives mostly in the tool layer: few, well-named tools with descriptions that say when to use them and what they return; strict JSON schemas; server-side validation; timeouts and retries with idempotency keys; errors returned as tool results the model can act on ("NOT_FOUND, valid format is LM-24000..."); explicit stop criteria; budgets (steps, $, time). Evaluate tool selection and argument accuracy, not just final answers.
**Trade-offs:** more tools = more confusion; group or route. Plan-then-execute vs ReAct: planning helps long tasks, costs an extra call. Parallel tool calls cut latency but complicate dependencies.
**Lab:** w2_04 part A, `lab/agents/tools.py`.

### Q11. Your agent gets stuck in a loop. Fix it
**Talk track:** Two layers. **Guard:** max steps, cost/time budget, detect repeated identical calls and A-B-A-B oscillation, consecutive-error limit; on first detection inject a corrective message listing what was tried; on second, stop with a graceful handoff. **Root cause from traces:** tool returns empty without saying so, ambiguous tool descriptions, missing "not found" semantics, the model can't see its earlier results (context truncation), no stop condition in the prompt, overlapping tools.
**Red flags:** only "set max_iterations"; not reading traces.
**Lab:** w2_04 part B / `--offline`, `Agent._loop_reason`.

### Q12. Design memory for a long-running assistant
**Talk track:** Separate working memory (current thread: sliding window + rolling summary/compaction), semantic memory (durable user facts: key-value with timestamps and source), episodic memory (past sessions, retrieved by similarity). Write policy: extract only durable, user-stated facts; newer supersedes older; dedupe. Read policy: retrieve top-k relevant, cap tokens. Users can view, edit, delete (GDPR).
**Trade-offs:** remembering too much = wrong personalisation and privacy risk; too little = repetitive UX. Summaries lose detail (keep IDs and decisions). Memory competes with retrieval for context.
**Lab:** w2_04 part C, `lab/agents/memory.py`.

## Output reliability

### Q13. Make LLM output always valid JSON
**Talk track:** (1) Native structured outputs / constrained decoding against a JSON Schema: syntax-valid by construction. (2) Otherwise a forced tool call with a strict schema. (3) Otherwise parse → validate (Pydantic) → feed the error back for one repair → fail loudly. Plus: watch `stop_reason == max_tokens` (truncation is the #1 real cause), keep schemas flat, add semantic validators (ranges, enums, cross-field rules), and track repair/failure rate.
**Trade-offs:** constrained decoding can slightly hurt reasoning quality on complex tasks: let the model reason in a field first (`reasoning` before `answer`). Schema-valid ≠ correct: evaluate field accuracy.
**Lab:** w2_05 part A, `lab/reliability/json_output.py`.

### Q14. Detect and reduce hallucinations
**Talk track:** Define: unfaithful to sources (RAG) vs factually wrong (closed-book). Reduce: better retrieval (most are retrieval misses), abstain instruction rewarded in evals, citations per claim, quote-then-answer for critical fields, narrower prompts, structured output for facts. Detect: citation checks, numeric/ID consistency against sources (cheap, catches costly errors), claim-level verification with a judge (faithfulness score), sampling consistency for closed-book. Act: block, regenerate, or disclose uncertainty.
**Trade-offs:** verification adds latency and cost, so apply it by risk tier (pricing/legal answers yes, chit-chat no). Over-strict abstention hurts usefulness: track both hallucination rate and answer rate.
**Lab:** w2_05 part B, `lab/reliability/hallucination.py`.

## Evaluation

### Q15. Build an eval suite for a customer support bot
**Talk track:** Start from real traffic: sample and redact tickets, cluster by intent, weight toward high-volume and high-risk. Categories: policy facts, account actions (tool use), out-of-scope, escalation, adversarial/injection, multilingual, PII. Assertions cheapest first: deterministic checks → tool-call checks → calibrated judge with rubric. Report per category, plus cost and latency. Gate releases on no category regressing beyond tolerance vs baseline. Online: sample production conversations for judge + human review; resolution rate, escalation rate, CSAT; feed failures back as new cases.
**Trade-offs:** golden answers go stale when policy changes (version them with the KB); judge cost; small sets have wide CIs.
**Lab:** w2_06 `--suite`, `data/eval_cases.jsonl`.

### Q16. LLM-as-a-judge: how to make it trustworthy
**Talk track:** Treat the judge as a model to validate. Specific rubric with binary or 3-point scale; reasoning before verdict; reference answers where possible; pairwise with position swap; a different/stronger model than the generator; then calibrate on 100-200 human-labeled examples: agreement, Cohen's kappa (>0.6 good), and which direction it errs (too lenient is worse for safety). Re-calibrate when judge prompt/model changes; spot-check in production.
**Biases to name:** position, verbosity, self-preference, style over substance, sycophancy toward confident answers.
**Lab:** w2_06 `--calibrate`, `lab/evals/judge.py`.

## Security and privacy

### Q17. Block prompt injection in a tool-using agent
**Talk track:** You can't fully prevent it in the model, so limit the blast radius. Least-privilege tools and per-user scoped credentials; side-effecting tools require confirmation; taint tracking (once untrusted content is in context, block or gate actions); spotlight/delimit untrusted content; output allow-lists (no arbitrary URLs/markdown images = no exfiltration); detection classifiers as signal; red-team eval set in CI; monitoring and kill switch.
**Trade-offs:** gating actions adds friction; tune by risk (reading is free, paying requires a human). Detection alone is bypassable.
**Lab:** w3_07 part B (run with approver deny vs allow), `lab/security/injection.py`.

### Q18. Redact PII before it hits the model
**Clarify:** which data, which jurisdiction (GDPR), does the vendor retain data, who may see restored values?
**Talk track:** Detect (regex + checksums for structured IDs; NER like Presidio / Azure AI Language for names and addresses, multilingual), replace with typed consistent placeholders, keep the mapping in a vault scoped to the request/user, restore in output only for authorised users. Redact logs and traces too. Measure recall of the detector on a labeled sample (missed PII is the costly error).
**Trade-offs:** over-redaction hurts answer quality (e.g. redacting lot numbers); pseudonymisation vs anonymisation; latency of NER. Sometimes the better answer is a private deployment / data processing agreement rather than redaction.
**Lab:** w3_07 part A, `lab/security/pii.py`.

## Customisation

### Q19. Fine-tune vs RAG vs prompting: pick one and defend it
**Talk track:** Default order: prompting (fast, cheap to iterate) → RAG when the model needs knowledge it lacks or that changes (policies, inventory), with citations → fine-tuning when you need behaviour/format/style/latency at volume that prompting can't reliably get, or to distill a big model into a small cheap one. They combine: RAG + light fine-tune for format is common.
**Defend with criteria:** knowledge freshness, need for citations/auditability, data volume and label quality, latency/cost at volume, team MLOps capacity, eval evidence that the simpler option plateaued.
**Example answer:** "For a support bot over our T&Cs, RAG: policies change monthly, answers must cite clauses, and we have no labeled dialogue data. I'd fine-tune later only to distill the routing/classification step to a small model once we have 10K logged examples."
**Lab:** GUIDE + `lab/finetune/lora_train.py` docstring.

### Q20. Fine-tune a small model with LoRA on 5K examples
**Talk track:** Data first: dedupe, clean, consistent format, hold-out 10%, plus a task eval set also run on base+prompt. LoRA on all linear layers, r=16, alpha=32, LR 1e-4..2e-4, 2-3 epochs, cosine, loss on assistant tokens only; QLoRA if memory-bound. Monitor eval loss for overfitting; check general prompts for forgetting. Ship merged or as hot-swappable adapters; version adapter + data + eval results together (Azure ML registry / MLflow).
**Trade-offs:** 5K teaches behaviour, not facts; r too high overfits; quality of 500 great examples > 5K noisy.
**Lab:** `lab/finetune/lora_train.py` (run on Azure ML GPU compute).

## Serving and production

### Q21. Serve an open model at scale with batching, KV cache, quantization
**Talk track:** Use a serving engine (vLLM / TGI / SGLang): continuous batching (throughput), PagedAttention (KV memory without fragmentation), prefix caching (shared system prompt), quantization (AWQ/GPTQ int4/int8 weights, fp8 KV) to fit more concurrent sequences, tensor parallelism for big models, speculative decoding for latency. Autoscale on queue depth / tokens per second, not CPU. Measure TTFT, inter-token latency, throughput, cost per 1M tokens; re-run evals after quantization.
**Numbers:** KV per token = 2 x layers x kv_heads x head_dim x bytes. 8B model (GQA): ~131 MB per 1K tokens at fp16. On a 24 GB GPU: fp16 weights leave room for ~7 concurrent 4K chats, int4 for ~29.
**Lab:** w3_08 part B, `lab/serving/capacity.py`.

### Q22. Stream responses over SSE and handle disconnects
**Talk track:** SSE over HTTP: `text/event-stream`, events with ids, explicit `done`/`error` events, heartbeats every ~10-15 s, disable proxy buffering. On disconnect: detect it and cancel the upstream generation (stop paying). Resume: buffer events per stream (Redis with TTL, since reconnects can hit another replica) and honour `Last-Event-ID`. Persist the final message so a page refresh shows it. Idempotency: client-generated message id so retries don't double-send.
**Trade-offs:** SSE (simple, one-way, works through proxies) vs WebSockets (bidirectional, needed for voice/interrupts). Continue-generating-after-disconnect is sometimes desired (user comes back), so it's a product choice.
**Lab:** `lab/serving/sse_app.py`, w3_08 exercise 1.

### Q23. Trace every step of a multi-agent workflow
**Talk track:** One trace per user request, spans for each agent step, LLM call, tool call, retrieval, and handoff; propagate context across services (OTel). Attributes: agent, model, prompt version, tokens, cost, latency, tool name/args hash/error, retrieval doc ids. Follow OTel GenAI semantic conventions; export to App Insights / Langfuse / Phoenix. Redact PII. Use traces for debugging, cost attribution per feature/tenant, and turning failures into eval cases.
**Trade-offs:** full prompt/response capture vs privacy and storage cost: sample, redact, or store hashes with on-demand capture.
**Lab:** w2_04 (span tree), w3_08 part C, `lab/ops/tracing.py`.

### Q24. Roll back a bad prompt change in production
**Talk track:** Prevention and cure are the same system: prompts as versioned, immutable artifacts (hash), aliases (prod/canary) as pointers, eval suite as CI gate, canary with sticky user bucketing, guard metrics (judge pass rate, thumbs-down, escalation, JSON failure, cost), auto-rollback on breach after minimum samples, and every response logs prompt+model version. Rollback = flip the pointer, invalidate version-scoped caches, post-mortem, add the failure as eval cases.
**Trade-offs:** canary needs enough traffic for signal; leading metrics (JSON failures, latency) are fast but shallow; lagging (CSAT) are slow but meaningful.
**Lab:** w3_08 part A, `lab/ops/prompt_registry.py`.

### Q25. Design ChatGPT-style chat for 1M daily users
**Clarify:** messages per user, conversation length, latency SLO, free vs paid tiers, regions, features (files, tools, memory), budget per DAU.
**Talk track (sizing first):** 1M DAU x 8 msgs = 8M req/day ≈ 93 rps avg, ~280 rps peak; at 1.5K in / 350 out tokens that's ~100K output tokens/s at peak. Then architecture: clients → API gateway (auth, per-user rate limits/quotas by tier) → chat service (stateless, conversation store e.g. Cosmos/Postgres, sharded by user) → streaming tier (SSE) → model gateway (routing, fallback across regions/providers, retries, quotas, prompt caching) → tools/RAG services. Cross-cutting: context management (truncation/summarisation), moderation, observability, evals and online sampling, cost dashboards.
**Trade-offs:** self-host vs API (control and unit cost vs ops burden and capacity risk), consistency of conversation history across regions, cost per DAU vs quality (routing), memory features vs privacy.
**Lab:** w3_08 part B (`chat_traffic`), capstone.

---

## For the PO conversation (bonus)

Every one of these questions has a business translation. Practise saying both:

| Engineering metric | Business sentence |
|---|---|
| recall@5 by query type | "For VIN/lot lookups we find the right document 100% of the time; for free-text policy questions 75%, so that's where we invest." |
| judge-calibrated pass rate per category | "The bot is right 92% of the time on fees and deadlines; on claims eligibility only 70%, so those go to a human for now." |
| $ per conversation, p95 latency | "Each conversation costs 0.4 cents and answers in under 2 seconds; at current volume that's EUR X/month vs Y FTE hours saved." |
| attack success rate | "In 50 attempted manipulations, none led to an unauthorised action, because write actions require confirmation." |
| canary guard + rollback | "Any prompt change goes to 10% of users first and rolls back automatically if quality drops 3 points." |
