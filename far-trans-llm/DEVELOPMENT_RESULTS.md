# Development results: two FAR-Trans LLM adaptations

These completed development experiments compare an Encoder and a Ranker with
simple baselines. They are paper adaptations, not full reproductions.
Improvement is not required for a useful comparison.

**Provenance.** The runs below ship with the course starter as a reference
implementation (packaged pilot, RTX 5070 Ti Laptop GPU); no new inference was
performed for them here. This project builds on the **Ranker** arm only; the
project's own ranker runs (M4 MacBook Air, MPS float16) and their ablation
chain are reported in the last section of this file, in the paper, and in
`outputs/` artifacts.

## Results on the same 100 users

Binary nDCG@10 is higher when purchased assets appear nearer the top.
The primary mean includes all 100 users; empty truth contributes zero.
Only 11 users have future Buy labels; the other 89 have empty truth.
The second column of scores uses those same 11 nonempty-truth users.

| Method | All 100 users | Nonempty 11 users |
|---|---:|---:|
| **Popularity** | **0.0286** | **0.2599** |
| CBF | 0.0201 | 0.1827 |
| Latest buy | 0.0277 | 0.2520 |
| Latest buy or sell | 0.0271 | 0.2464 |
| Original-text TF-IDF CBF | 0.0235 | 0.2140 |
| LLM-Rec-inspired encoder | 0.0254 | 0.2306 |
| LLMRank with fallback | 0.0201 | 0.1827 |

## What the comparison says

- **Popularity is best in this sample; Latest buy is second (0.0277).**
  This is not a general ranking of methods across datasets or populations.
- The Encoder exceeds its own original-text TF-IDF control (0.0254 vs 0.0235),
  but remains below Popularity and both recency baselines.
- The Ranker equals the initial candidate-order control (0.0201).
  **22 of 100 responses were invalid** and used the original CBF order;
  the reported score includes these fallbacks, not just valid LLM outputs.
- All methods retain the matched 100-user cohort; no empty-truth or fallback
  user is dropped. With only 11 labelled users, this is a small, uncertain
  comparison, not a universal conclusion about whether LLMs help recommendation.

## Shared protocol and limitations

The cutoff is 2021-06-01 exclusive; future Buy labels end on 2021-07-01 exclusive.
Warm users are chosen from past information, not future purchases; repeats are
allowed. The Encoder ranks all 767 eligible assets. The Ranker reorders 50 fixed
CBF candidates using past purchases and an as-of profile.

Both use **Qwen/Qwen3-1.7B**, greedy decoding with thinking off, an 8192-token
context, and encoder/ranker output limits of 160/512 tokens. Generated text is
not automatically factually validated. No significance, causal paraphrase benefit,
profitability, or validated suitability is established. This is not investment advice.

## Hardware and timing

The runs used an RTX 5070 Ti Laptop GPU, CUDA bfloat16, torch 2.11.0+cu128,
and transformers 4.57.6. Both reused cached generations, so their recorded times
are **not comparable cold-run, end-to-end timings**. Monetary and energy costs
were not measured. See the README for pinned commands and optional dependencies.

## Paper adaptations and next step

The Encoder adapts LLM-Rec paraphrasing with TF-IDF, not its trained model.
The Ranker adapts LLMRank recency prompting without ICL or permutation aggregation.
[Method notes](METHOD_NOTES.md) explains both prompts and how outputs are used.
Use the [README](README.md) to continue on GitHub.

## This project's own ranker runs (ablation chain)

Same development protocol (cutoff 2021-06-01 exclusive, 30-day Buy horizon, the
same 100 users, binary nDCG@10, fallback-inclusive), run on an M4 MacBook Air
(MPS, float16). Each row is a separate frozen run; each change builds on the
previous one.

| Configuration | All 100 users | Nonempty 11 users | Fallbacks |
|---|---:|---:|---:|
| Candidate order (= CBF control) | 0.0201 | 0.1827 | — |
| LLMRank, ISIN listwise, no profile | 0.0201 | 0.1827 | 27/100 |
| LLMRank, ISIN listwise, with profile | 0.0201 | 0.1827 | 23/100 |
| LLMRank, alias contract (A01–A50) | 0.0130 | 0.1186 | 2/100 |
| LLMRank, alias + repeat-purchase signal | 0.0189 | 0.1721 | 3/100 |
| LLMRank, alias + repeat + pointwise scoring | 0.0203 | 0.1848 | 0/100 |

Reading the chain: the supplied ISIN-based ranker shows no gain over the
candidate order on this split; the profile ablation changes fallback frequency
(27 → 23) but not the score; the alias contract alone lowers the score because
it unmasks harmful permutations previously hidden behind fallbacks; the
repeat-purchase instruction recovers most of the gap; pointwise scoring
slightly exceeds the control with zero fallbacks. The last configuration was
frozen and run once on the official 433-user protocol (mean nDCG@10 0.2105 vs
0.1919 for the unchanged candidate order, +9.7%; 106/433 users served by the
documented context-budget fallback). Exact commands and flags are in the root
[README](../README.md); per-run artifacts live under `outputs/` (git-ignored,
available on request).
