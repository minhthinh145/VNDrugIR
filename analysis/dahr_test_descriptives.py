"""Exploratory §5 descriptives for DAHR on test (prereg 2026-10-22-fjcai-dahr).

Reads the frozen BM25/dense/hybrid runs and the two committed DAHR test runs;
metrics come from scripts.run_vimedaqa_retrieval.evaluate_dev_config (the
evaluator behind test-prereg-eval.json), so rows are like-for-like with B1-B3.
Ablations are reranked in memory; nothing is written except
dahr/test-descriptives.json (refused if it exists). Exploratory only.
Run from the repo root: PYTHONPATH=.:src python analysis/dahr_test_descriptives.py
"""

from __future__ import annotations

import json
import statistics
import sys

import scripts.run_vimedaqa_retrieval as rvr
from scripts.run_vimedaqa_retrieval import (
    load_chunks, load_occurrences, load_qrels, load_questions_jsonl, read_jsonl, sha256_file,
)
from vndrugir.eval.metrics import ndcg_at_k
from vndrugir.retrieval.dahr import (
    build_drug_lexicon, compile_lexicon_pattern, extract_anchors, match_scores, rerank,
)
from vndrugir.vimedaqa.data import normalized_context
from pathlib import Path

ROOT = Path("data/processed/vimedaqa-drug-2026-10-11")
DAHR = ROOT / "dahr"
CONFIG = "200-40"
OUT = DAHR / "test-descriptives.json"
LEXICON_SHA = "028100f4d3d32726a22b621cb33c6f4563bc4da0593290a67ad70abb77cc9f1e"
SEL = (0.03, 0.0, 0.0)


def load_run(path: Path):
    rows = {r["query_id"]: r for r in read_jsonl(path)}
    return ({q: [tuple(x) for x in r["ranking"]] for q, r in rows.items()},
            {q: float(r["latency_ms"]) for q, r in rows.items()})


def rrf_single(ranking):
    return [(cid, 1.0 / (60 + i)) for i, (cid, _) in enumerate(ranking, start=1)]


def main() -> int:
    if OUT.exists():
        sys.exit(f"refusing to overwrite {OUT}")
    questions = [q for q in load_questions_jsonl(ROOT / "questions.jsonl")
                 if q["split"] == "test" and normalized_context(q["context"])]
    qids = [q["question_id"] for q in questions]
    chunks_raw = list(read_jsonl(ROOT / f"chunks-{CONFIG}.jsonl"))
    lexicon = build_drug_lexicon(sorted({c["title"] for c in chunks_raw}))
    import hashlib
    assert hashlib.sha256("\n".join(sorted(lexicon)).encode()).hexdigest() == LEXICON_SHA
    pattern = compile_lexicon_pattern(lexicon)
    passage_text = {c["chunk_id"]: f"{c['title']} {c['content']}" for c in chunks_raw}
    title_of = {c["chunk_id"]: c["title"] for c in chunks_raw}
    anchors = {q["question_id"]: extract_anchors(q["question"], lexicon, lexicon_pattern=pattern)
               for q in questions}

    files = {
        "bm25": ROOT / "runs" / f"test-{CONFIG}-bm25.jsonl",
        "dense": ROOT / "runs" / f"test-{CONFIG}-dense.jsonl",
        "hybrid": ROOT / "runs" / f"test-{CONFIG}-hybrid.jsonl",
        "dahr": DAHR / f"test-{CONFIG}-dahr.jsonl",
        "dahr_exploratory_0.03_0.001_0": DAHR / f"test-{CONFIG}-dahr-exploratory.jsonl",
    }
    rankings, latencies = {}, {}
    for name, path in files.items():
        rankings[name], latencies[name] = load_run(path)

    # ablations at selected λ (in memory)
    rankings["dahr_without_dense"] = {q: rerank(rrf_single(rankings["bm25"][q]), anchors[q], passage_text, SEL) for q in qids}
    rankings["dahr_without_bm25"] = {q: rerank(rrf_single(rankings["dense"][q]), anchors[q], passage_text, SEL) for q in qids}
    rankings["bm25_rrf_single"] = {q: rrf_single(rankings["bm25"][q]) for q in qids}
    rankings["dense_rrf_single"] = {q: rrf_single(rankings["dense"][q]) for q in qids}
    ident = {}
    for name, lam in (("drop_drug", (0.0, 0.0, 0.0)), ("drop_strength", (0.03, 0.0, 0.0)), ("drop_unit", (0.03, 0.0, 0.0))):
        ref = "hybrid" if name == "drop_drug" else "dahr"
        same = sum([c for c, _ in rerank(rankings["hybrid"][q], anchors[q], passage_text, lam)]
                   == [c for c, _ in rankings[ref][q]] for q in qids)
        ident[name] = {"lambdas": lam, "identical_to": ref, "identical_rankings": same, "n": len(qids)}
    for name in ("dahr_without_dense", "dahr_without_bm25", "bm25_rrf_single", "dense_rrf_single"):
        latencies[name] = latencies["hybrid"]
    rvr.SYSTEMS = tuple(rankings)

    common = (load_chunks(ROOT / f"chunks-{CONFIG}.jsonl"), load_occurrences(ROOT / "context-occurrences.jsonl"),
              load_qrels(ROOT / "qrels-doc.tsv"), load_qrels(ROOT / f"qrels-passage-{CONFIG}.tsv"))
    summary, per_query = rvr.evaluate_dev_config(questions, rankings, latencies, *common)
    for name in ("dahr_without_dense", "dahr_without_bm25", "bm25_rrf_single", "dense_rrf_single"):
        summary[name].pop("latency_p50_ms", None)
        summary[name].pop("latency_p95_ms", None)
    # sanity vs frozen test-prereg-eval.json
    frozen = json.loads((ROOT / "test-prereg-eval.json").read_text())["summary"]
    for s in ("bm25", "dense", "hybrid"):
        for k, v in frozen[s].items():
            assert abs(summary[s][k] - v) < 1e-12, (s, k, summary[s][k], v)

    def cat(a):
        return "lexical_sensitive" if (a.strength or a.unit) else "mixed" if a.drug else "semantic"
    categories = {}
    for c in ("lexical_sensitive", "mixed", "semantic"):
        sub = [q for q in questions if cat(anchors[q["question_id"]]) == c]
        s, _ = rvr.evaluate_dev_config(sub, rankings, latencies, *common)
        categories[c] = {"questions": len(sub), "articles": len({q["article_url"] for q in sub}),
                         **{sysname: {"passage_ndcg@10": s[sysname]["passage_ndcg@10"],
                                      "passage_mrr@10": s[sysname]["passage_mrr@10"]}
                            for sysname in ("bm25", "dense", "hybrid", "dahr", "dahr_exploratory_0.03_0.001_0")}}

    pq = load_qrels(ROOT / f"qrels-passage-{CONFIG}.tsv")
    qtext = {q["question_id"]: q["question"] for q in questions}
    # error class (4): within DAHR top-10 an irrelevant passage sits above a relevant one it was below in hybrid
    err4 = []
    for q in qids:
        gold = pq.get(q, {})
        h = [c for c, _ in rankings["hybrid"][q]]
        d = [c for c, _ in rankings["dahr"][q]]
        hpos = {c: i for i, c in enumerate(h)}
        top = d[:10]
        moved = [(i_c, r_c) for a, i_c in enumerate(top) if gold.get(i_c, 0) == 0
                 for r_c in top[a + 1:] if gold.get(r_c, 0) >= 1 and hpos[r_c] < hpos[i_c]]
        if moved:
            err4.append({"query_id": q, "question": qtext[q], "drug_anchors": sorted(anchors[q].drug),
                         "irrelevant_promoted": moved[0][0], "irrelevant_title": title_of[moved[0][0]],
                         "relevant_demoted": moved[0][1], "relevant_title": title_of[moved[0][1]],
                         "delta_ndcg@10": ndcg_at_k(d, gold, 10) - ndcg_at_k(h, gold, 10)})
    err4.sort(key=lambda e: (e["delta_ndcg@10"], e["query_id"]))
    ndcg_down = sum(per_query["dahr"][q]["passage_ndcg@10"] < per_query["hybrid"][q]["passage_ndcg@10"] - 1e-12 for q in qids)
    ndcg_up = sum(per_query["dahr"][q]["passage_ndcg@10"] > per_query["hybrid"][q]["passage_ndcg@10"] + 1e-12 for q in qids)
    # error class (4b): ≥2 drug anchors and best gold passage has M_drug < 1
    multi = [q for q in qids if len(anchors[q].drug) >= 2]
    err4b = []
    for q in multi:
        gold = pq.get(q, {})
        best = max(gold.values()) if gold else 0
        gp = sorted(c for c, g in gold.items() if g == best and best >= 1)
        if gp and all(match_scores(anchors[q], passage_text[c])[0] < 1 for c in gp):
            err4b.append({"query_id": q, "question": qtext[q], "drug_anchors": sorted(anchors[q].drug),
                          "gold_title": title_of[gp[0]],
                          "gold_m_drug": max(match_scores(anchors[q], passage_text[c])[0] for c in gp),
                          "delta_ndcg@10": per_query["dahr"][q]["passage_ndcg@10"] - per_query["hybrid"][q]["passage_ndcg@10"]})
    err4b.sort(key=lambda e: (e["delta_ndcg@10"], e["query_id"]))

    result = {
        "label": "EXPLORATORY (prereg §5) — no confirmatory claim",
        "questions": len(qids), "articles": len({q["article_url"] for q in questions}),
        "summary_article_mean": summary,
        "ablation_identities": ident,
        "ablation_note": "dahr_without_dense/bm25 = DAHR at selected λ on single-source RRF lists 1/(60+rank); compare with bm25_rrf_single/dense_rrf_single (rank-preserving, = bm25/dense ranking)",
        "query_categories": categories,
        "per_question_ndcg_vs_hybrid": {"up": ndcg_up, "down": ndcg_down, "tied": len(qids) - ndcg_up - ndcg_down},
        "error_class_4": {"definition": "within DAHR top-10, a grade-0 passage ranks above a grade>=1 passage that hybrid ranked above it",
                          "count": len(err4), "examples": err4[:5]},
        "error_class_4b": {"definition": ">=2 drug anchors and every max-grade gold passage has M_drug < 1",
                           "multi_drug_questions": len(multi), "count": len(err4b),
                           "mean_delta_ndcg@10": statistics.fmean([e["delta_ndcg@10"] for e in err4b]) if err4b else None,
                           "examples": err4b[:5]},
        "inputs_sha256": {p.name: sha256_file(p) for p in files.values()},
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("questions", "articles", "ablation_identities", "per_question_ndcg_vs_hybrid")}, indent=1))
    for s, v in summary.items():
        print(s, {k: round(x, 4) for k, x in v.items()})
    for c, v in categories.items():
        print(c, v["questions"], v["articles"], {s: round(v[s]["passage_ndcg@10"], 4) for s in ("bm25", "dense", "hybrid", "dahr")})
    print("err4", len(err4), "err4b", len(err4b), "of", len(multi))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
