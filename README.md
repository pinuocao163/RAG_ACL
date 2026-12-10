# Reread or Retrieve? Paired Counterfactual Evaluation of Post-Answer Review in Search Agents

Official main codebase for **Reread or Retrieve? Paired Counterfactual Evaluation of Post-Answer Review in Search Agents** (ACL 2027 submission).

This repository contains the core multi-step search agent harness, paired counterfactual post-answer review (PAR) framework, experiment runners, figure scripts, and CPU-only deterministic table verifier. Large artifacts (LLM checkpoints, 21M-passage `wiki-18` E5/BM25 indices, and per-question JSONL dumps) are excluded from Git and supplied via CLI paths at runtime.

---

## Repository Structure

```text
.
├── README.md
├── requirements-cpu.txt            # Minimal CPU dependencies for deterministic table verification
├── requirements.txt                # Full CPU + GPU (vLLM / Transformers / Matplotlib) dependencies
└── rag_build/
    ├── heldout_task/               # Search-agent runtime & evaluation harness
    │   ├── evaluate.py             # Question loading, EM/F1 scoring, metric summarization
    │   ├── capture.py              # Trajectory logging helpers
    │   └── rag_env/                # BudgetLimits, QuestionContext, vLLM & E5 DenseRetriever services
    ├── heldout_programs/           # Agent loop implementations
    │   ├── seed/src/program.py     # Base Search-R1-style multi-step search agent
    │   ├── ett/src/program.py      # Tagged-passage wrapper (Table 1)
    │   ├── ett_no_sanitization/    # Unsanitized tagged wrapper (Table 1)
    │   ├── search_o1/src/program.py# Search-o1-style reasoning wrapper (Table 1)
    │   └── par_evidence_review/    # Evidence-review agent helpers
    ├── par_budget_study.py         # Core frozen-state extraction, lexical guard, acceptance & seat apportionment
    ├── par_routing_features.py     # Trajectory & post-retrieval features for matched-cap routers
    ├── par_sq8_search.cpp          # Scalar-quantized int8 dense scoring kernel
    ├── bm25_fts5.py                # 21M-passage SQLite FTS5 Okapi BM25 retriever
    ├── make_splits.py              # Disjoint cohort split construction (ID + NFKC deduplicated)
    ├── par_human_audit.py          # Blinded human audit packet generator & IAA statistics
    ├── reproduce_acl2027_tables.py # Deterministic CPU verification of all 117 printed paper cells
    ├── make_acl2027_figures.py     # Generates Figures 1–3
    ├── run_par_*.py                # Main GPU experiment entrypoints (mapped below)
    └── analyze_par_*.py            # Paired bootstrap, power analysis, and routing diagnostics
```

---

## Quick Start: CPU Table Verification

Given archived per-question JSONL outputs (`eval_runs/par_acl2027` and `eval_runs/par_native_controls`), all **126 printed cells** across Tables 2, 3a, 3b, 4, A2b, A4b, A8, and A9 recompute deterministically on CPU with zero GPU usage:

```bash
pip install -r requirements-cpu.txt
cd rag_build
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 python -B reproduce_acl2027_tables.py \
    <path/to/eval_runs/par_acl2027> \
    <path/to/eval_runs/par_native_controls> \
    all
```

Individual table subcommands: `table2`, `table3a`, `table3b`, `table4`, `tableA2b`, `tableA4b`, `tableA8`, `tableA9`.

---

## Main Experiment Entrypoints (GPU)

All experiment scripts share the same `rag_env` Search-R1 loop (`vllm==0.10.1`, `transformers==4.57.6`, greedy `temperature=0`, `intfloat/e5-base-v2` over FlashRAG `wiki-18`):

| Paper Section / Table | Script | Purpose |
| :--- | :--- | :--- |
| §3, Table 1, Table A3 | `run_par_repeated_e2e_runs.py`, `analyze_par_power.py` | Identical-settings greedy vLLM rerun variance & paired vs. E2E power analysis |
| §4.1, Table 2 | `run_par_native_study.py`, `run_par_action_validation.py` | Paired Keep / Reread / Retrieve factorial on Original, Confirmation, and locked New validation (2,700 Qs) |
| §4.1, Table A2b | `run_par_equal_unseen_newval.py` | Equal-3 unseen-passage control on searched unmatched stops (top-40 `Q` top-up) |
| §4.3, Table 3a, Table A6 | `run_par_depth0_followup_2x2.py`, `run_par_depth0_bridge_2x2.py`, `prepare_par_depth0_bm25.py` | Zero-search $2{\times}2$ first-search intervention with lower-ranked `Q`, bridge-query, and BM25 follow-ups |
| §4.3, Table 3b, Table A4b | `run_par_depth0_runtime_newval.py`, `run_par_knowledge_only_control.py`, `run_par_always_search_prompt.py`, `run_par_sampled_thinking_200.py` | Deployable zero-search runtime triggers (`Show`/`Hide`, short/thinking), knowledge-only control, prompt-level always-search E2E baseline, and sampled thinking check (`T=0.6`) |
| §5, Table A7 | `run_par_search_r1_validation.py`, `run_par_ppo_self_review.py`, `run_par_qwen25_base_review.py`, `run_par_query_rewrite_control.py`, `run_par_dual_model_guard_audit.py`, `run_par_semantic_break_audit.py` | Search-R1 Trained validation (1,800 Qs), 3-rung reviewer ladder, history-only query rewriting, blinded dual-LLM relation & semantic break audits |
| §6, Table 4 | `analyze_par_reviewer_diagnostics.py`, `analyze_par_trained_robustness.py` | Matched-cap (10% review / 5% retrieval) heuristic, transferred Ridge, and cross-fitted in-domain tree routers |
| App. D | `run_par_scale_14b.py` | 14B scale replication (`Qwen3-14B` & `Qwen2.5-14B-Instruct`) |
| App. G, Table A8 | `run_par_multirun_newval500.py` | Three independent greedy vLLM runs of Original vs. Always-search + paired PAR on 500 locked questions |
| App. G, Table A9 | `run_par_cross_family_500.py`, `run_par_mistral_concise_self.py`, `run_par_mistral_ext_review.py` | Cross-family & cross-scale replication (`Qwen3-4B`, `InternLM3-8B-Instruct`, `Mistral-7B-Instruct-v0.3` default self, controlled concise self, and external `Qwen3-8B` review) |
| Figures 1–3 | `make_acl2027_figures.py` | Regenerates all manuscript figures |

---

## License

Code in this repository is released for research use. Underlying benchmarks (`FlashRAG` / `wiki-18`), embedding models (`e5-base-v2`, MIT), and LLMs (`Qwen3`, `Qwen2.5`, `Mistral-7B-Instruct-v0.3`, `InternLM3-8B-Instruct` under Apache-2.0; `Llama-3.1-8B-Instruct` under Llama 3.1 Community License) remain subject to their original licenses.
