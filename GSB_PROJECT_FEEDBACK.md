# GSB Final Project Feedback - Daria Lapko

Individual submission. Draft feedback, not a grade or a defence decision.

## C1 - Lead with the null result on a fixed candidate pool

**Keep:** The unchanged CBF order and the two Qwen reranker arms use the same 50 candidates. Both reranker arms match the unchanged order at 0.0201 all-user nDCG@10 on the development split, despite changing the served Top-10 for 60 users. The profile ablation changes fallback frequency, not the measured ranking score. Report this as no gain observed on this split, not equivalence or a result for the official cohort.

**Revise:** List the inputs each method actually consumed. Holding candidate membership and order fixed isolates the effect of deploying this reranker on the shortlist; it does not by itself make the reranker and the CBF scoring rule feature-identical. Keep the profile on/off contrast separate from the original-order comparison. Treat an alias output contract as proposed until a matched run has tested it.

## C2 - Separate changed rankings from parse failures

Trace one valid response that changed the Top-10 and explain why the score did not move: no relevant purchase in the shortlist, no change at a relevant rank, or empty truth. Separately show one invalid response that served the unchanged CBF order. Tie the reported 27 and 23 fallbacks to their exact run receipts. The repository's separate starter-reference table reports 22 fallbacks; label it as a different run so readers do not attach that count to either paper arm. Give the instructor access to the matching artefacts without posting transaction histories or raw prompts in the public repository.

The reviewed version contains development results only. Freeze one configuration on development evidence, score it and its original-order control on the same GSB v2 users, and link the evaluator output, predictions, commit, settings, and command. **Major if left unresolved:** a final reranking claim with no same-candidate original-order control is a C1 Major; presenting an unrun alias variant or an unscored submission as a completed result is a C2 Major. The development draft makes neither claim.
