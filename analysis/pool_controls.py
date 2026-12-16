"""Post-submission analysis: pool-level controls and diagnostics for the defence.

Computes, on the exact candidate pools of the submitted official run:
  * recency-only and combined (buy_count + recency) heuristic rankings,
  * pool oracle nDCG@10 and candidate recall,
  * the repeat-vs-new-purchase decomposition of the LLM gain over the control,
  * how often the pointwise top-10 boundary sits on a tied score.

This is a post-submission follow-up to the AI review; it is not part of the
submitted benchmark results and runs no LLM inference.
"""
import argparse
import csv
import json
import math
import statistics
import sys
from collections import defaultdict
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

    # last pre-cutoff Buy date per (user, isin), with the starter's own filters
    seen, last_date = set(), defaultdict(dict)
    with (args.data_dir / 'transactions.csv').open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            key = tuple(sorted(row.items()))
            if key in seen:
                continue
            seen.add(key)
            if (int(row['transactionID']) < 0 or row['transactionType'] != 'Buy'
                    or row['ISIN'] not in assets):
                continue
            d = row['timestamp'][:10]
            if d < cutoff and d > last_date[row['customerID']].get(row['ISIN'], ''):
                last_date[row['customerID']][row['ISIN']] = d

    # candidate pools and per-user buy counts from the recorded prompts
    pools, counts = {}, {}
    with args.prompts.open() as f:
        for line in f:
            rec = json.loads(line)
            p = rec['prompt']
            payload = json.loads(p[p.index('{'):p.rindex('}') + 1])
            pools[rec['user_id']] = [c['ISIN'] for c in payload['candidate_assets']]
            counts[rec['user_id']] = {e['ISIN']: e['buy_count']
                                      for e in payload['buy_history_counts']}
    assert set(pools) == set(users), 'user mismatch in prompts'

    def mean_ndcg(rank_fn):
        return statistics.mean(starter.ndcg10(rank_fn(u), truth.get(u, set())) for u in users)

    def heur_recency(u):
        ld = last_date[u]
        return [i for _, i in sorted(enumerate(pools[u]),
                key=lambda t: (ld.get(t[1], '') == '', ld.get(t[1], ''), t[0]))[:k]]

    def heur_combined(u):
        c, ld = counts[u], last_date[u]
        return [i for _, i in sorted(enumerate(pools[u]),
                key=lambda t: (-c.get(t[1], 0), ld.get(t[1], '') == '', ld.get(t[1], ''), t[0]))[:k]]

    def oracle(u):
        t, pool = truth.get(u, set()), pools[u]
        return [i for i in pool if i in t][:k] + [i for i in pool if i not in t][:k]

    print(f'recency-only heuristic : {mean_ndcg(heur_recency):.6f}')
    print(f'combined (count+rec)   : {mean_ndcg(heur_combined):.6f}')
    print(f'ORACLE on the 50-pool  : {mean_ndcg(oracle):.6f}')
    recall = [1.0 if truth.get(u, set()) & set(pools[u]) else 0.0 for u in users]
    print(f'candidate recall (user has >=1 truth asset in pool): {statistics.mean(recall):.4f}')

    # repeat-vs-new decomposition of the LLM gain over the control
    llm_rank = {}
    with (args.run_dir / 'predictions_final.csv').open() as f:
        for row in csv.DictReader(f):
            llm_rank.setdefault(row['user_id'], []).append(row['ISIN'])

    def dcg_split(ranking, u):
        t, c = truth.get(u, set()), counts[u]
        rep = sum(1 / math.log2(i + 2) for i, isin in enumerate(ranking[:k])
                  if isin in t and c.get(isin, 0) > 0)
        new = sum(1 / math.log2(i + 2) for i, isin in enumerate(ranking[:k])
                  if isin in t and c.get(isin, 0) == 0)
        return rep, new

    tot = {'llm_rep': 0, 'llm_new': 0, 'ctrl_rep': 0, 'ctrl_new': 0}
    for u in users:
        r, n = dcg_split(llm_rank[u], u)
        tot['llm_rep'] += r; tot['llm_new'] += n
        r, n = dcg_split(pools[u][:k], u)
        tot['ctrl_rep'] += r; tot['ctrl_new'] += n
    print('raw DCG sums (not normalised):', {kk: round(v, 2) for kk, v in tot.items()})
    d_rep, d_new = tot['llm_rep'] - tot['ctrl_rep'], tot['llm_new'] - tot['ctrl_new']
    share = d_rep / (d_rep + d_new) * 100 if d_rep + d_new else 0
    print(f'DCG gain from repeat purchases: {d_rep:.2f}, from new purchases: {d_new:.2f} '
          f'(repeat share of gain: {share:.0f}%)')

    # how often the pointwise top-10 boundary sits on a tied score (served users)
    ties_boundary = served = 0
    with (args.run_dir / 'final_responses.jsonl').open() as f:
        for line in f:
            rec = json.loads(line)
            if rec.get('fallback'):
                continue
            served += 1
            resp = rec['raw_response']
            scores = json.loads(resp[resp.index('{'):resp.rindex('}') + 1])
            vals = sorted(scores.values(), reverse=True)
            if len(vals) > k and vals[k - 1] == vals[k]:
                ties_boundary += 1
    print(f'served users: {served}; top-10 boundary sits on a tied score for {ties_boundary} '
          f'({ties_boundary / served * 100:.0f}%)')


if __name__ == '__main__':
    main()
