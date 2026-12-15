# Zero-Shot LLM Reranking on FAR-Trans

Course project (LLM4Rec): does a small open-weight LLM (Qwen3-1.7B), used as a
zero-shot reranker, beat the initial order of the fixed candidate list it
receives?

**Answer on the official GSB evaluation set: yes, marginally.** On the 433
official users (cutoff 2021-09-01, 60-day window) our pointwise reranker with a
repeat-purchase prompt signal scores mean nDCG@10 **0.2105** against **0.1919**
for the unchanged candidate order of the exact same 50 candidates
(+9.7%). Both scores verified with the official evaluator
(`fkn_final_evaluate.py`); see the paper for the full evidence chain.

Development results (100-user development protocol, cutoff 2021-06-01) and the
step-by-step ablation (output contract, prompt signal, scoring mode) are in the
paper and in [development results](far-trans-llm/DEVELOPMENT_RESULTS.md).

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

## Reproducing the official result

Python 3.12; inference additionally needs torch and transformers (pinned
versions in `far-trans-llm/README.md`). Data: the public FAR-Trans dataset
(<https://researchdata.gla.ac.uk/1658/>). Model: `Qwen/Qwen3-1.7B`
(1.7 billion parameters), revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`,
greedy decoding, thinking disabled, 8192-token context.

The official user list comes from the course's GSB final package
(`users.txt`, 433 IDs, `protocol_id far-trans-gsb-fkn-final-433-v1`).

```bash
cd far-trans-llm
python ranker.py \
  --data-dir /path/to/FAR-Trans \
  --output-dir outputs/official_pointwise_repeat \
  --users-file /path/to/users.txt \
  --cutoff 2021-09-01 --horizon-days 60 \
  --model Qwen/Qwen3-1.7B \
  --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e \
  --device auto --on-invalid fallback \
  --no-profile --prompt-repeat-signal --score-pointwise
```

Add `--allow-download` on the first run in a fresh environment. The run resumes
from `generation_cache/` if interrupted. On an M4 MacBook Air (MPS, float16)
the 433-user run takes ~5 hours.

The final one-method submission file is
`outputs/official_pointwise_repeat/predictions_final.csv` (method
`llmrank_pointwise_repeat`, 4330 rows, header `method,user_id,rank,ISIN`),
validated with the official evaluator:

```bash
python3 fkn_final_evaluate.py --data-dir /path/to/FAR-Trans \
  --predictions outputs/official_pointwise_repeat/predictions_final.csv
```

## Output contract and fallback policy

Candidates are labelled A01–A50 in the prompt. In the default listwise mode the
model returns ten alias codes; with `--score-pointwise` (the submitted
configuration) it returns a JSON object mapping every alias to a 0–10 score,
and the top-10 ranking is derived by descending score with ties broken by the
original candidate order. Any unparseable or over-budget response falls back to
the unchanged candidate order for that user and is recorded. Official run:
106/433 fallbacks (24.5%), all due to the fixed 8192-token context budget
(longer pre-cutoff histories of the official buyer-conditioned cohort); zero
parse failures among served responses.

Dataset and protocol SHA-256 hashes are verified before comparison. These
experiments are not investment advice.
