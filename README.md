# Zero-Shot LLM Reranking on FAR-Trans

Course project (LLM4Rec): does a small open-weight LLM (Qwen3-1.7B), used as a
zero-shot reranker, beat the order of the fixed candidate list it receives —
when both see the same information?

**Answer on the development protocol: no.** On 100 warm development users
(cutoff 2021-06-01 exclusive, 30-day future Buy horizon) the reranker exactly
ties the unchanged candidate order (binary nDCG@10: 0.0201 all-user macro mean,
0.1827 nonempty-truth mean), while recency baselines win via repeat purchases.
A controlled prompt ablation (with vs. without a structured user profile)
changes model behaviour — invalid responses drop from 27 to 23 of 100 — but
not accuracy. Negative and null results are reported as such.

## Repository layout

- `far-trans/` — classical starter: data loading, evaluation protocol, and the
  four baselines (popularity, CBF, latest buy, latest buy or sell).
- `far-trans-llm/` — the LLM methods: the **Ranker** used in this study, plus
  an optional Encoder provided by the course starter as a starting point (not
  used in this study). Every run writes generations, raw responses, parsed
  rankings, per-user metrics and a run manifest. See the
  [primary guide](far-trans-llm/README.md),
  [method notes](far-trans-llm/METHOD_NOTES.md) and
  [development results](far-trans-llm/DEVELOPMENT_RESULTS.md).

## Reproduction

Python 3.12; inference additionally needs torch and transformers (pinned
versions in `far-trans-llm/README.md`). Data: the public FAR-Trans dataset
(<https://researchdata.gla.ac.uk/1658/>). Model: `Qwen/Qwen3-1.7B`, revision
`70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, greedy decoding, thinking disabled,
8192-token context, 512-token generation budget.

```bash
cd far-trans-llm
python ranker.py \
  --data-dir /path/to/FAR-Trans \
  --output-dir outputs/no_profile \
  --max-users 100 --candidate-count 50 \
  --model Qwen/Qwen3-1.7B \
  --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e \
  --device auto --on-invalid fallback --no-profile
```

Add `--allow-download` on the first run in a fresh environment; drop
`--no-profile` for the profile-ablation arm. Add `--prepare-only` to inspect
prompts without loading the model.

Dataset and protocol SHA-256 hashes are verified before comparison. These
experiments are not investment advice.
