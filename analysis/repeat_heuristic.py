"""Post-submission analysis: repeat-buy heuristic control on the official cohort.

Builds a no-LLM baseline on the exact same candidate pools as the submitted
run: sort the 50 candidates by the user's pre-cutoff buy_count (descending),
ties broken by the original candidate order. Scores it with the official
evaluator's data loading and writes a predictions CSV that can be verified
independently with fkn_final_evaluate.py. Also runs a paired bootstrap on
per-user nDCG deltas (llmrank vs candidate-order control, llmrank vs
heuristic).

This is a post-submission follow-up to the AI review; it is not part of the
submitted benchmark results and runs no LLM inference.
"""
import argparse
import csv
import json
import random
import statistics
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package-dir', type=Path, required=True,
                        help='Course GSB final package (protocol.json, users.txt, far_trans_starter/)')
    parser.add_argument('--data-dir', type=Path, required=True, help='FAR-Trans dataset root')
    parser.add_argument('--run-dir', type=Path, required=True,
                        help='Official run outputs (official_pointwise_repeat/)')
    parser.add_argument('--prompts', type=Path, required=True,
                        help='ranker_prompts.jsonl with prompts for all 433 users (official_check/)')
    parser.add_argument('--out-csv', type=Path, default=Path('predictions_repeat_heuristic.csv'))
    args = parser.parse_args()

    sys.path.insert(0, str(args.package_dir))
    from far_trans_starter import starter

    protocol = json.loads((args.package_dir / 'protocol.json').read_text(encoding='utf-8'))
    cutoff, horizon = protocol['cutoff'], protocol['horizon_days']
    assets, profiles, history, truth, end, excluded = starter.load_data(
        args.data_dir, cutoff, horizon)
    users = starter.select_users(profiles, history, protocol['cohort'], None,
                                 args.package_dir / protocol['users_file'])
    k = protocol['k']
    print(f'users={len(users)} assets={len(assets)} cutoff={cutoff} horizon={horizon}')

    # build heuristic rankings from the recorded prompts
    rankings = {}
    with args.prompts.open() as f:
        for line in f:
            rec = json.loads(line)
            payload = json.loads(rec['prompt'][rec['prompt'].index('{'):rec['prompt'].rindex('}') + 1])
            cands = payload['candidate_assets']  # A01..A50 in original candidate order
            counts = {e['ISIN']: e['buy_count'] for e in payload['buy_history_counts']}
            scored = sorted(enumerate(cands),
                            key=lambda t: (-counts.get(t[1]['ISIN'], 0), t[0]))
            rankings[rec['user_id']] = [c['ISIN'] for _, c in scored[:k]]
    assert set(rankings) == set(users), 'user mismatch in prompts'

    # per-user nDCG with the evaluator's own truth and ndcg10
    records, heur_per_user = [], {}
    for user in users:
        relevant = truth.get(user, set())
        nd = starter.ndcg10(rankings[user], relevant)
        heur_per_user[user] = nd
        records.append({'relevant_count': len(relevant), 'ndcg_at_10': nd})
    print('heuristic summary:', json.dumps(starter.aggregate(records), indent=2))

    with args.out_csv.open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['method', 'user_id', 'rank', 'ISIN'])
        for user in users:
            for r, isin in enumerate(rankings[user], 1):
                w.writerow(['repeat_buy_heuristic', user, r, isin])
    print('wrote', args.out_csv)

    # paired bootstrap on per-user deltas from the run's own metrics file
    per = {}
    with (args.run_dir / 'per_user.json').open() as f:
        for e in json.load(f):
            per.setdefault(e['method'], {})[e['user_id']] = e['ndcg_at_10']
    llm, ctrl = per['llmrank'], per['candidate_order_first10']
    ulist = list(users)
    rng = random.Random(42)

    def boot_ci(deltas):
        boot = sorted(statistics.mean(deltas[rng.choice(ulist)] for _ in ulist)
                      for _ in range(10000))
        return boot[250], boot[9750]

    deltas = {u: llm[u] - ctrl[u] for u in ulist}
    lo, hi = boot_ci(deltas)
    print(f'llmrank mean={statistics.mean(llm.values()):.6f}  control mean={statistics.mean(ctrl.values()):.6f}')
    print(f'paired delta={statistics.mean(deltas.values()):.6f}  bootstrap 95% CI=[{lo:.6f}, {hi:.6f}]')

    deltas_h = {u: llm[u] - heur_per_user[u] for u in ulist}
    lo, hi = boot_ci(deltas_h)
    print(f'heuristic mean={statistics.mean(heur_per_user.values()):.6f}')
    print(f'llmrank - heuristic delta={statistics.mean(deltas_h.values()):.6f}  95% CI=[{lo:.6f}, {hi:.6f}]')


if __name__ == '__main__':
    main()
