import argparse, csv, importlib.util, json, sys
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("d", help="completed run output directory")
parser.add_argument("--data-dir", type=Path,
                    help="FAR-Trans data directory (contains transactions.csv); needed for the truth-based section")
parser.add_argument("--starter-dir", type=Path,
                    default=Path(__file__).resolve().parent.parent / "far-trans")
args = parser.parse_args()
d = args.d

print("== metrics ==")
for name, v in json.load(open(f"{d}/metrics.json")).items():
    print(name, v)

rt = json.load(open(f"{d}/run_manifest.json"))["runtime"]
print("\ninvalid:", rt["raw_invalid_count"], "| parse repaired:", rt["parse_repair_count"],
      "| new calls:", rt.get("new_calls"), "| cache hits:", rt.get("cache_hits"),
      "| device:", rt.get("device"), rt.get("dtype"), "| include_profile:", rt.get("include_profile"))

secs = {}
for line in open(f"{d}/generations.jsonl"):
    r = json.loads(line)
    secs[r["cache_key"]] = r["response"]["seconds"]
print("LLM generation seconds (unique requests):", round(sum(secs.values()), 1))

rows = defaultdict(dict)
for row in csv.DictReader(open(f"{d}/predictions.csv")):
    rows[row["method"]].setdefault(row["user_id"], []).append((int(row["rank"]), row["ISIN"]))
lists = lambda m: {u: [i for _, i in sorted(v)] for u, v in rows[m].items()}
a, b = lists("llmrank"), lists("candidate_order_first10")
fb = set()
for line in open(f"{d}/final_responses.jsonl"):
    r = json.loads(line)
    if r["fallback"]:
        fb.add(str(r["user_id"]))
valid = [u for u in a if u not in fb]
print("\nvalid responses:", len(valid))
print("valid, identical to CBF order:", sum(a[u] == b[u] for u in valid))
print("valid, same 10 items reordered:", sum(a[u] != b[u] and set(a[u]) == set(b[u]) for u in valid))
print("valid, pulled items from positions 11-50:", sum(set(a[u]) != set(b[u]) for u in valid))


def load_per_user(d):
    """Return {user_id: {method: {ndcg, relevant_count}}} from per_user.csv or .json."""
    csv_path, json_path = Path(d) / "per_user.csv", Path(d) / "per_user.json"
    if csv_path.exists():
        records = list(csv.DictReader(open(csv_path)))
    elif json_path.exists():
        records = json.load(open(json_path))
    else:
        return {}
    out = defaultdict(dict)
    for r in records:
        out[str(r["user_id"])][r["method"]] = {
            "ndcg": float(r["ndcg_at_10"]),
            "relevant_count": int(r["relevant_count"]),
        }
    return out


per_user = load_per_user(d)

print("\n== per-user nDCG@10 delta (llmrank - candidate_order_first10) ==")
deltas = []
for uid, methods in per_user.items():
    if "llmrank" in methods and "candidate_order_first10" in methods:
        delta = methods["llmrank"]["ndcg"] - methods["candidate_order_first10"]["ndcg"]
        deltas.append((delta, uid))
higher = sum(1 for delta, _ in deltas if delta > 0)
lower = sum(1 for delta, _ in deltas if delta < 0)
print(f"llmrank higher: {higher} | lower: {lower} | equal: {len(deltas) - higher - lower}")
for title, selected in (
        ("largest positive deltas", sorted((x for x in deltas if x[0] > 0),
                                           key=lambda t: (-t[0], t[1]))[:5]),
        ("largest negative deltas", sorted((x for x in deltas if x[0] < 0),
                                           key=lambda t: (t[0], t[1]))[:5])):
    print(f"{title}:")
    if not selected:
        print("  none")
    for delta, uid in selected:
        m = per_user[uid]
        print(f"  {uid}  {delta:+.4f}  "
              f"(llmrank={m['llmrank']['ndcg']:.4f}, "
              f"candidate_order={m['candidate_order_first10']['ndcg']:.4f})")

print("\n== invalid/fallback responses by error type ==")
responses_path = Path(d) / "final_responses.jsonl"
if responses_path.exists():
    responses = [json.loads(line) for line in open(responses_path) if line.strip()]
    fallbacks = [r for r in responses if r.get("fallback")]
    print(f"fallback users: {len(fallbacks)} / {len(responses)}")
    for error, count in Counter(r.get("error") or "unknown" for r in fallbacks).most_common():
        print(f"  {count:3d}  {error}")
else:
    print("final_responses.jsonl not found")


def load_truth(d, data_dir, starter_dir):
    """Recompute future-purchase truth sets from the raw data via the starter."""
    cutoff, horizon = "2021-06-01", 30
    manifest_path = Path(d) / "run_manifest.json"
    if manifest_path.exists():
        manifest = json.load(open(manifest_path))
        cutoff = manifest.get("cutoff", cutoff)
        end = manifest.get("end_exclusive")
        if end:
            horizon = (date.fromisoformat(str(end)[:10])
                       - date.fromisoformat(str(cutoff)[:10])).days or horizon
    spec = importlib.util.spec_from_file_location(
        "provided_far_trans_starter", Path(starter_dir) / "starter.py")
    starter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(starter)
    _assets, _profiles, _history, truth, _end, _excluded = starter.load_data(
        Path(data_dir), cutoff, horizon)
    return truth


def best_rank(ranking, relevant):
    ranks = [i + 1 for i, isin in enumerate(ranking) if isin in relevant]
    return min(ranks) if ranks else None


print("\n== future-purchase users: llmrank vs candidate_order_first10 ==")
truth = None
if args.data_dir:
    try:
        truth = load_truth(d, args.data_dir, args.starter_dir)
    except Exception as exc:  # keep the existing sections usable without raw data
        print(f"could not load truth from {args.data_dir}: {type(exc).__name__}: {exc}")
if truth is None:
    print("truth labels unavailable; pass --data-dir <FAR-Trans data directory> to evaluate")
else:
    future_users = sorted(uid for uid, methods in per_user.items()
                          if methods.get("llmrank", {}).get("relevant_count", 0) > 0)
    counts = Counter()
    for uid in future_users:
        relevant = truth.get(uid, set())
        llm_rank = best_rank(a.get(uid, []), relevant)
        cand_rank = best_rank(b.get(uid, []), relevant)
        if llm_rank is None and cand_rank is None:
            verdict = "neither in top-10"
        elif cand_rank is None:
            verdict = "llmrank only"
        elif llm_rank is None:
            verdict = "candidate order only"
        elif llm_rank < cand_rank:
            verdict = "llmrank higher"
        elif llm_rank > cand_rank:
            verdict = "candidate order higher"
        else:
            verdict = "same rank"
        counts[verdict] += 1
        show = lambda r: "-" if r is None else str(r)
        print(f"  {uid}  truly_purchased={len(relevant)}  "
              f"llmrank_best={show(llm_rank)}  candidate_best={show(cand_rank)}  {verdict}")
    print("summary:", ", ".join(f"{k}={v}" for k, v in sorted(counts.items())) or "no future-purchase users")
