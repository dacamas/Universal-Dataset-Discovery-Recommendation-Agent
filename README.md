# Universal Dataset Discovery & Recommendation Agent

An access-aware dataset search engine. You describe the data you need in plain English; it
searches 20 dataset repositories, works out what you are actually allowed to do with each result,
ranks accordingly, and explains itself.

The premise is that **"can I get this data?" is a first-class ranking signal, not a footnote.** Most
dataset search treats every result as equally obtainable. In reality a Hugging Face dataset is one
`load_dataset()` call away, an ICPSR study needs an institutional login, and a dbGaP study needs a
data access committee to approve your research plan. This system classifies that difference from
published metadata, ranks with it, and — for anything restricted — surfaces the official
application pathway instead of a download link.

Everything runs on free and open components: open-weight models via Hugging Face, public APIs, and
a single Colab notebook that builds itself from scratch on Run All.

---

## Contents

- [What it does](#what-it-does)
- [Quickstart](#quickstart)
- [Architecture](#architecture)
- [Access model](#access-model)
- [Repository coverage](#repository-coverage)
- [Evaluation](#evaluation)
- [Results from this run](#results-from-this-run)
- [Outputs](#outputs)
- [Limitations and known issues](#limitations-and-known-issues)
- [What I would do next](#what-i-would-do-next)

---

## What it does

```
natural-language query
  → query understanding (rule parser, optionally refined by a local LLM)
  → multi-repository harvest (20 connectors, health-probed and circuit-broken)
  → unified 46-field schema, enrichment, cross-repository deduplication
  → BM25 + dense embeddings → weighted fusion → cross-encoder rerank
  → access classification (evidence-first, never guessed)
  → suitability scoring → access-aware final ranking
  → grounded explanation + access pathway
  → Gradio interface
```

Each result comes back with its access level, whether it can actually be downloaded
programmatically, what ML projects it could support, what features you would likely be working
with, and — where the data is not open — the concrete steps to apply for it.

## Quickstart

Open `universal_dataset_discovery_agent.ipynb` in Google Colab, select a GPU runtime, and
**Runtime → Run all**. The notebook installs its own dependencies, mounts Drive for caching,
detects hardware, picks a model tier to match, harvests the catalogue, builds the indexes, runs the
full evaluation, and launches a Gradio interface with a public share link.

A T4 is enough. On CPU it still runs end to end — retrieval, access classification, ranking and the
entire evaluation are LLM-free; only query refinement and the written recommendation degrade to
deterministic fallbacks. Set `CONFIG["use_llm"] = False` to skip the model entirely.

Expensive stages (harvest, tuning grid, LLM evaluation) checkpoint to Drive keyed by config hash,
so a crashed or interrupted session resumes rather than restarting. `clear_checkpoints()` forces a
full rebuild; `reset_cache()` clears everything.

## Architecture

**Retrieval.** BM25 (`rank_bm25`) and dense embeddings (`BAAI/bge-small-en-v1.5`, FAISS) are fused
by weighted min-max normalisation, then the top 50 candidates are reranked by
`cross-encoder/ms-marco-MiniLM-L-6-v2`. Fusion weights and BM25 parameters were tuned on the dev
split and frozen before the test split was touched.

**Ranking.** Relevance feeds a suitability score over eleven weighted components (task
compatibility, modality, size, target availability, documentation, metadata completeness, licence
clarity, geography, recency, quality). The final score blends suitability with an *access fit* term
whose weight depends on what you asked for: 0.35 when you said you need to download the data, 0.03
when you said you don't care about access restrictions.

**Generation.** `Qwen/Qwen2.5-7B-Instruct` in 4-bit, with 3B and 1.5B fallbacks selected
automatically from GPU size, system RAM and free disk. Every generation is audited against the
evidence block it was given: numbers, URLs and dataset names absent from the evidence are flagged,
as is any phrasing that suggests circumventing access controls.

**Degradation.** No FAISS falls back to NumPy; no `sentence-transformers` falls back to BM25-only;
no `rank_bm25` falls back to a pure-Python implementation; no LLM falls back to the rule parser and
templated explanations. A repository that fails is skipped and reported, never faked.

## Access model

Six access levels — `open`, `registration_required`, `restricted`, `controlled`, `private`,
`unknown` — plus flags for download availability, authentication, application, approval,
institutional affiliation, data use agreements and secure-environment requirements.

Classification is **evidence-first and precedence-ordered**: an explicit repository field wins;
failing that, high-precision phrase rules over the licence and terms text; failing that, a
repository-level prior, and only for repositories that are genuinely uniform (Zenodo, Figshare and
Dataverse are deliberately excluded, because they host both open and restricted material). If
nothing matches, the record stays `unknown` rather than being guessed into a category. Every
classification stores the evidence string and its source, and the notebook asserts that no record
is classified without evidence.

**The system never attempts to bypass access controls.** It never authenticates, never retries a
401 or 403, never follows paywall workarounds, and never downloads executable or serialised
payloads. Restricted and controlled records never receive a download URL — they receive the
official application pathway. This is enforced by a download guard and verified by a security
self-test cell that runs on every execution (13/13 controls passed in this run).

## Repository coverage

20 connectors across four tiers. Each carries an honest `api_status`, and a repository that
contributed nothing is distinguishable from one that was never asked.

| Tier | Repositories |
|---|---|
| 1 — general | Hugging Face, OpenML, UCI, Zenodo, Figshare, Dryad, Mendeley Data, Harvard Dataverse, Kaggle |
| 2 — government / statistical | Statistics Canada, Data.gov, World Bank, NOAA, USGS |
| 3 — research access-controlled | ICPSR, UK Data Service, PhysioNet |
| 4 — controlled biomedical | NIH dbGaP, All of Us, NIAGADS |

ICPSR, UK Data Service, PhysioNet, Dryad and Mendeley are harvested through the public keyless
**DataCite REST API** filtered by registered DOI prefix — real metadata, no invented endpoints.
Kaggle is `credentials_required` and stays disabled unless your own `kaggle.json` is already
present; it never guesses credentials. All of Us is a `documented_limitation`: its three access
tiers appear as records explicitly marked `curated_from_official_documentation`, not as API results.

## Evaluation

The evaluation deliberately **does not** split datasets into train and test — that would measure
nothing about retrieval. Instead it builds a **Dataset Discovery Benchmark** of 160 natural-language
queries with graded relevance labels (2 = highly relevant, 1 = partially, 0 = not), split 60/20/20
**on queries**, stratified by domain and access variant. Fusion weights and BM25 parameters were
tuned on dev, confirmed on val, then the configuration was frozen (hash recorded) before the test
split was scored once.

Metrics: Recall@1/5/10, Precision@5/10, Hit@1/5/10, MRR, MAP, NDCG@5/10, cross-checked against
`ranx`. Experiments cover four access scopes (open-only through all-discoverable), a six-way
retrieval ablation, an LLM grounding and access-accuracy audit with LLM-as-judge plus a manual
review export, and an error analysis.

## Results from this run

Run on a Colab T4 (15.6 GB GPU, 13.6 GB RAM), 2026-08-11. Config hash `573b7a92e130`.

**Catalogue:** 6,074 raw records harvested → 2,834 unique datasets after enrichment and dedup
(1,230 duplicates consolidated across repositories). 13 of 20 connectors returned data.

| Access level | Datasets |
|---|---|
| open | 1,427 |
| unknown | 1,286 |
| restricted | 59 |
| controlled | 50 |
| private | 12 |
| registration_required | 0 |

**Retrieval ablation** (test split, NDCG@10) — the ordering here is the most defensible result in
the project, because every variant is scored against the same labels and the same candidate pool:

| Variant | NDCG@10 | MRR |
|---|---|---|
| A — BM25 only | 0.624 | 0.969 |
| B — Dense only | 0.516 | 0.897 |
| C — Hybrid | 0.647 | 0.986 |
| D — Hybrid + cross-encoder | 0.609 | 0.936 |
| E — + suitability scoring | 0.636 | 0.956 |
| **F — + access-aware ranking** | **0.690** | 0.966 |

Hybrid beats either retriever alone. The cross-encoder *hurt* NDCG under these labels — noted
rather than hidden, and discussed below. Access-aware ranking gives the largest single gain, which
is the central claim of the project.

**Access scope experiment:** indexing restricted and controlled metadata alongside open data raised
absolute Recall@10 by +0.0010 and NDCG@10 from 0.645 to 0.690. Small, but it is achieved *without
any capability to download* the restricted material — the gain comes from surfacing datasets a
researcher can legitimately apply for.

**LLM audit** (20 generations): 0 unsupported numbers, 0 unsupported URLs, 0 policy-risk phrases,
access statements correct in 78% of the 24 made. LLM-as-judge (1–4 scale): grounding 2.44,
relevance 2.89, completeness 2.89, usefulness 2.44.

**Security self-test:** 13/13 controls passed, including "restricted data is never marked
automatically downloadable" (0 violations across 2,834 records) and "every access classification
has recorded evidence" (0 without).

## Outputs

Written to `outputs/` on Drive: `dataset_catalog.csv` / `.json`, `retrieval_results.csv`,
`final_rankings.csv`, `evaluation_results.csv`, `ablation_results.csv`, `access_level_results.csv`,
`error_analysis.csv`, `repository_statistics.csv`, `benchmark_queries.csv`,
`llm_grounding_audit.csv`, `llm_judge_results.csv`, `manual_review_llm.csv`,
`security_checks.csv`, `run_manifest.json`, `final_report.txt`, and `figures/`.

---

## Limitations and known issues

I would rather ship this with the problems written down than have you discover them yourself.

### The headline metrics are inflated and should not be quoted on their own

Relevance labels are **programmatic weak labels** derived from metadata, not human judgements. They
are far too permissive: the benchmark averages **89 highly-relevant and 561 partially-relevant
datasets per query** out of 2,834. Two consequences:

- **Recall@k is meaningless here.** Recall@10 ≈ 0.016 is arithmetic, not failure — ten slots cannot
  cover 89 relevant items.
- **Precision@5 ≈ 0.88 is inflated.** When a fifth of the catalogue counts as partially relevant,
  a mediocre result often scores as a hit.

Use these numbers **comparatively** (variant A vs variant F, scope A vs scope D), which is what the
ablation and access experiments do. Do not read them as absolute quality. `manual_review_llm.csv`
exists so the gap against human judgement can be measured; that measurement has not been done yet.

### Three healthy repositories contributed zero datasets

OpenML, UCI and Figshare all passed the health probe (25, 10 and 25 records respectively) but hold
**0 datasets in the final catalogue**. Their records are dropped by the enrichment filter, which
requires a description or keywords, and these connectors' list endpoints do not return either. The
records exist; the filter discards them. This is a bug, not a repository outage, and it means the
catalogue is more Dataverse/StatCan-weighted than intended.

### Domain assignment picks the first lexicon match, not the best one

`_lex_hits` returns matching domains in dictionary order and the code takes `[0]`, so a single
incidental keyword can override many strong ones. In the interface this shows up as a
frontotemporal-dementia proteomics study catalogued under `finance`, and a USGS hydrologic database
under `healthcare`. Ranking does not use `domain`, so results are unaffected — but the explanation
text says "catalogued under 'finance', not the requested 'healthcare'", which looks wrong because
it *is* wrong. The fix is to score domains by hit count rather than take the first.

### 45% of the catalogue has unresolved access

1,286 datasets are `unknown`, overwhelmingly from Harvard Dataverse (813) and Mendeley (304), whose
list endpoints don't expose an access field. This is by design — the classifier will not guess —
but it means access-aware ranking operates on a partly blind catalogue. `registration_required`
never fires at all in this run, which suggests the rule for it is too narrow rather than that no
such datasets exist.

### The cross-encoder underperformed

Variant D scores below variant C. The likely cause is the weak labels rather than the model: the
cross-encoder optimises semantic relevance to the query text, while the labels reward metadata
attribute overlap. Under human labels I would expect this to reverse. It is left in the frozen
configuration because it was chosen on dev before the test split was touched, and swapping it out
afterwards would be exactly the kind of post-hoc tuning the freeze exists to prevent.

### Nothing was profiled in this run

`actually sampled & profiled: 0`. Live profiling downloads sample bytes and is off in the request
path by default because it dominates interactive latency. Every "rows / columns" figure therefore
comes from repository metadata, and most repositories don't state them — hence the very common
"not stated". Tick the profile box in the interface to sample a specific result and get real column
names and feature guidance.

### Coverage is bounded by 44 seed topics

The catalogue is harvested from a fixed topic list, so queries outside it return the least-bad
available rows rather than nothing. The interface now shows an absolute match score alongside the
relative relevance and warns when a whole page is weak — a query like "personality traits" honestly
reports a 0% best match — but a warning is not a fix. Broader harvesting or per-query live search
would be.

### Other

- Repository availability varies day to day. In this run `data.gov` and NIAGADS were unreachable,
  Harvard Dataverse timed out during the health probe, Zenodo rate-limited, and NOAA's CKAN facet
  tripped the circuit breaker. Every evaluation number is conditional on the catalogue actually
  built that day.
- The LLM states access correctly 78% of the time. The deterministic explanation and access pathway
  on each card are derived from the classified metadata and are not subject to this error rate —
  prefer them over the generated prose where they disagree.
- Deduplication consolidated 1,230 records; 11 possible residual duplicates and 2 cases where
  mirror copies disagree about access level remain in `error_analysis.csv`.

## What I would do next

1. Fix the enrichment filter and domain scoring — both are small and both cost real coverage and
   credibility today.
2. Hand-label 200–300 query/dataset pairs to calibrate the weak labels, then re-run the ablation.
   Nearly every metric caveat above traces back to the labels.
3. Widen access classification for the two big `unknown` sources by fetching per-record detail
   rather than relying on list endpoints.
4. Add live per-query search as a fallback when the catalogue comes back weak.

---

## Notes on scope and conduct

This project discovers and describes datasets. It does not obtain, mirror, or redistribute
restricted data, and it does not help anyone else do so. Discovery, metadata access, download
availability and authorisation are treated as four separate questions throughout, because
conflating them is how tools like this end up encouraging people to route around controls that
exist for good reasons — particularly for the human-subjects and genomic data in tiers 3 and 4.

Repository metadata belongs to the respective repositories and their contributors, and is subject
to their terms. Model weights are subject to their own licences (Qwen2.5 under the Qwen licence,
BGE and the MiniLM cross-encoder under MIT/Apache-2.0).
