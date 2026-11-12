"""HD1/HD2 confirmatory statistics for DAHR (prereg 2026-10-22-fjcai-dahr §4).

Reads the frozen test hybrid run and the single DAHR test run; never writes
outside dahr/. Kept outside scripts/ so the frozen scripts tree is unchanged.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vndrugir.eval.metrics import ndcg_at_k, reciprocal_rank  # noqa: E402
from vndrugir.eval.stats import (  # noqa: E402
    aggregate_by_intent,
    bootstrap_ci,
    paired_differences,
    sign_flip_test,
)
from vndrugir.retrieval.dahr import (  # noqa: E402
    build_drug_lexicon,
    compile_lexicon_pattern,
    extract_anchors,
)
from vndrugir.vimedaqa.evaluation import (  # noqa: E402
    exclude_empty_context_questions,
)

DATA = ROOT / "data" / "processed" / "vimedaqa-drug-2026-10-11"
DAHR = DATA / "dahr"
CONFIG = "200-40"


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_qrels(path: Path) -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = {}
    with path.open(encoding="utf-8") as f:
        header = f.readline().rstrip("\n").split("\t")
        for line in f:
            row = dict(zip(header, line.rstrip("\n").split("\t")))
            qrels.setdefault(row["query_id"], {})[row["doc_id"]] = int(row["grade"])
    return qrels


def rankings(path: Path) -> dict[str, list[str]]:
    return {r["query_id"]: [c for c, _ in r["ranking"]] for r in load_jsonl(path)}


def per_query(run, qids, qrels, metric):
    out = {}
    for qid in qids:
        gold = qrels.get(qid, {})
        ids = run[qid]
        if metric == "ndcg":
            out[qid] = ndcg_at_k(ids, gold, 10)
        else:
            out[qid] = reciprocal_rank(ids[:10], {d: 1 for d, g in gold.items() if g >= 1})
    return out


def article_values(values, article_of):
    return aggregate_by_intent(values, {q: article_of[q] for q in values})


def compare(sys_vals, base_vals, article_of):
    a_sys = article_values(sys_vals, article_of)
    a_base = article_values(base_vals, article_of)
    diffs = paired_differences(a_sys, a_base)
    n = len(diffs)
    return {
        "n_questions": len(sys_vals),
        "n_articles": n,
        "dahr": sum(a_sys.values()) / n,
        "hybrid": sum(a_base.values()) / n,
        "mean_diff": sum(diffs) / n,
        "ci95": list(bootstrap_ci(diffs, resamples=10_000, seed=0)),
        "p_sign_flip": sign_flip_test(diffs, permutations=10_000, seed=0),
        "articles_up": sum(d > 0 for d in diffs),
        "articles_down": sum(d < 0 for d in diffs),
        "articles_tied": sum(d == 0 for d in diffs),
    }


def main(dahr_file: str = "test-200-40-dahr.jsonl", out_name: str = "test-stats.json") -> None:
    questions = [q for q in load_jsonl(DATA / "questions.jsonl") if q["split"] == "test"]
    questions = exclude_empty_context_questions(questions)
    article_of = {q["question_id"]: q["article_url"] for q in questions}
    qids = [q["question_id"] for q in questions]
    qrels = load_qrels(DATA / f"qrels-passage-{CONFIG}.tsv")
    chunks = load_jsonl(DATA / f"chunks-{CONFIG}.jsonl")
    lexicon = build_drug_lexicon(sorted({c["title"] for c in chunks}))
    pattern = compile_lexicon_pattern(lexicon)
    category = {}
    for q in questions:
        a = extract_anchors(q["question"], lexicon, lexicon_pattern=pattern)
        category[q["question_id"]] = (
            "lexical_sensitive" if (a.strength or a.unit)
            else "mixed" if a.drug else "semantic")

    runs = {
        "bm25": rankings(DATA / "runs" / f"test-{CONFIG}-bm25.jsonl"),
        "dense": rankings(DATA / "runs" / f"test-{CONFIG}-dense.jsonl"),
        "hybrid": rankings(DATA / "runs" / f"test-{CONFIG}-hybrid.jsonl"),
        "dahr": rankings(DAHR / dahr_file),
    }
    ndcg = {s: per_query(r, qids, qrels, "ndcg") for s, r in runs.items()}
    mrr = {s: per_query(r, qids, qrels, "mrr") for s, r in runs.items()}

    hd1 = compare(ndcg["dahr"], ndcg["hybrid"], article_of)
    ls = [q for q in qids if category[q] == "lexical_sensitive"]
    hd2 = compare({q: ndcg["dahr"][q] for q in ls}, {q: ndcg["hybrid"][q] for q in ls}, article_of)

    # Holm over {HD1, HD2}
    ps = sorted([("HD1", hd1["p_sign_flip"]), ("HD2", hd2["p_sign_flip"])], key=lambda x: x[1])
    adj, running = {}, 0.0
    for i, (name, p) in enumerate(ps):
        running = max(running, min(1.0, (len(ps) - i) * p))
        adj[name] = running
    for name, res in (("HD1", hd1), ("HD2", hd2)):
        res["p_holm"] = adj[name]
        res["supported"] = bool(res["mean_diff"] > 0 and adj[name] < 0.05 and res["ci95"][0] > 0)
        res["meets_sesoi_0.005"] = bool(res["mean_diff"] >= 0.005)

    cats = {}
    for cat in ("lexical_sensitive", "mixed", "semantic"):
        members = [q for q in qids if category[q] == cat]
        row = {"n_questions": len(members)}
        for s in runs:
            for mname, mv in (("ndcg@10", ndcg), ("mrr@10", mrr)):
                av = article_values({q: mv[s][q] for q in members}, article_of)
                row[f"{s}_{mname}"] = sum(av.values()) / len(av)
        row["n_articles"] = len(article_values({q: 0.0 for q in members}, article_of))
        cats[cat] = row

    overall = {}
    for s in runs:
        for mname, mv in (("ndcg@10", ndcg), ("mrr@10", mrr)):
            av = article_values(mv[s], article_of)
            overall[f"{s}_{mname}"] = sum(av.values()) / len(av)

    out = {
        "dahr_file": dahr_file,
        "n_scored_questions": len(qids),
        "overall_article_mean": overall,
        "HD1": hd1,
        "HD2": hd2,
        "query_categories_exploratory": cats,
        "protocol": "article mean; sign-flip 10k seed 0; bootstrap 10k seed 0; Holm {HD1,HD2}",
    }
    (DAHR / out_name).write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main(*sys.argv[1:])
