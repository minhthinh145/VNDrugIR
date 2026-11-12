"""DAHR with a development-only lexicon — exploratory, prereg 2026-11-09-dahr-dev-lexicon.

Reads the frozen snapshot only; writes to research/dahr-dev-lexicon-2026-11-09/.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "analysis"))

from dahr_test_stats import compare, load_jsonl, load_qrels, per_query  # noqa: E402
from vndrugir.retrieval.dahr import (  # noqa: E402
    _contains,
    _plain,
    build_drug_lexicon,
    build_lexicon_sha,
    compile_lexicon_pattern,
    extract_anchors,
    rerank,
)
from vndrugir.vimedaqa.evaluation import exclude_empty_context_questions  # noqa: E402

DATA = ROOT / "data" / "processed" / "vimedaqa-drug-2026-10-11"
OUT = ROOT / "research" / "dahr-dev-lexicon-2026-11-09"
CONFIG = "200-40"
FREEZE = json.loads((DATA / "dahr" / "freeze.json").read_text())
LAMBDAS = tuple(FREEZE["lambdas"])
FROZEN_LEXICON_SHA = FREEZE["lexicon_sha256"]
FROZEN_TEST_DAHR_NDCG = 0.8292302348864116


def article_mean(values: dict[str, float], article_of: dict[str, str]) -> float:
    from vndrugir.eval.stats import aggregate_by_intent

    av = aggregate_by_intent(values, {q: article_of[q] for q in values})
    return sum(av.values()) / len(av)


def run_variant(lexicon, split, questions, chunks_text, gold_of, hybrid, qrels):
    article_of = {q["question_id"]: q["article_url"] for q in questions}
    qids = [q["question_id"] for q in questions]
    pattern = compile_lexicon_pattern(lexicon) if lexicon else None
    rankings, n_drug, n_any, n_anchor_on_gold, changed_top10 = {}, 0, 0, 0, 0
    lexical_sensitive = []
    for q in questions:
        qid = q["question_id"]
        if pattern is not None:
            a = extract_anchors(q["question"], lexicon, lexicon_pattern=pattern)
        else:
            a = extract_anchors(q["question"], ())
        base = [(c, float(s)) for c, s in hybrid[qid]]
        ranked = rerank(base, a, chunks_text, LAMBDAS)
        rankings[qid] = [c for c, _ in ranked]
        n_drug += bool(a.drug)
        n_any += a.any()
        if a.strength or a.unit:
            lexical_sensitive.append(qid)
        if a.drug:
            golds = [_plain(chunks_text[d]) for d in gold_of.get(qid, ())]
            if any(all(_contains(x, g) for x in a.drug) for g in golds):
                n_anchor_on_gold += 1
        if rankings[qid][:10] != [c for c, _ in base][:10]:
            changed_top10 += 1
    base_rank = {qid: [c for c, _ in hybrid[qid]] for qid in qids}
    nd_sys = per_query(rankings, qids, qrels, "ndcg")
    nd_base = per_query(base_rank, qids, qrels, "ndcg")
    mrr_sys = per_query(rankings, qids, qrels, "mrr")
    mrr_base = per_query(base_rank, qids, qrels, "mrr")
    overall = compare(nd_sys, nd_base, article_of)
    ls = compare({q: nd_sys[q] for q in lexical_sensitive},
                 {q: nd_base[q] for q in lexical_sensitive}, article_of)
    return rankings, {
        "split": split,
        "lexicon_size": len(lexicon),
        "lexicon_sha256": build_lexicon_sha(lexicon),
        "n_questions": len(qids),
        "drug_anchor_queries": n_drug,
        "drug_anchor_rate": n_drug / len(qids),
        "reranked_queries_any_anchor": n_any,
        "drug_anchor_on_gold_passage": n_anchor_on_gold,
        "drug_anchor_on_gold_rate_among_anchored": (
            n_anchor_on_gold / n_drug if n_drug else None),
        "queries_top10_changed": changed_top10,
        "dahr_ndcg@10": overall["dahr"],
        "hybrid_ndcg@10": overall["hybrid"],
        "dahr_mrr@10": article_mean(mrr_sys, article_of),
        "hybrid_mrr@10": article_mean(mrr_base, article_of),
        "delta_ndcg@10": overall["mean_diff"],
        "ci95": overall["ci95"],
        "p_sign_flip": overall["p_sign_flip"],
        "articles_up": overall["articles_up"],
        "articles_down": overall["articles_down"],
        "articles_tied": overall["articles_tied"],
        "n_articles": overall["n_articles"],
        "lexical_sensitive": {k: ls[k] for k in (
            "n_questions", "n_articles", "dahr", "hybrid", "mean_diff", "ci95",
            "p_sign_flip", "articles_up", "articles_down", "articles_tied")},
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    all_q = load_jsonl(DATA / "questions.jsonl")
    chunks = load_jsonl(DATA / f"chunks-{CONFIG}.jsonl")
    qrels = load_qrels(DATA / f"qrels-passage-{CONFIG}.tsv")
    chunks_text = {c["chunk_id"]: f"{c['title']} {c['content']}" for c in chunks}
    title_of_doc = {c["document_id"]: c["title"] for c in chunks}
    dev_docs = {q["document_id"] for q in all_q if q["split"] == "dev"}
    test_docs = {q["document_id"] for q in all_q if q["split"] == "test"}
    assert not dev_docs & test_docs
    titles = {
        "L_full": sorted(set(title_of_doc.values())),
        "L_dev": sorted({title_of_doc[d] for d in dev_docs}),
        "L_nontest": sorted({t for d, t in title_of_doc.items() if d not in test_docs}),
    }
    lexicons = {k: build_drug_lexicon(v) for k, v in titles.items()}
    if build_lexicon_sha(lexicons["L_full"]) != FROZEN_LEXICON_SHA:
        print("STOP: L_full sha differs from frozen lexicon", file=sys.stderr)
        return 1
    for name, lex in lexicons.items():
        (OUT / f"lexicon-{name}.txt").write_text("\n".join(lex) + "\n", encoding="utf-8")

    results = {
        "label": "EXPLORATORY — prereg 2026-11-09-dahr-dev-lexicon; no confirmatory claim",
        "lambdas": list(LAMBDAS),
        "n_titles": {k: len(v) for k, v in titles.items()},
        "variants": {},
    }
    for split in ("test", "dev"):
        qs = exclude_empty_context_questions(
            [q for q in all_q if q["split"] == split])
        hybrid = {r["query_id"]: r["ranking"] for r in
                  load_jsonl(DATA / "runs" / f"{split}-{CONFIG}-hybrid.jsonl")}
        gold_of = {q["question_id"]: [d for d, g in qrels.get(q["question_id"], {}).items() if g >= 1]
                   for q in qs}
        for name, lex in lexicons.items():
            rankings, row = run_variant(lex, split, qs, chunks_text, gold_of, hybrid, qrels)
            if name == "L_full" and split == "test":
                frozen = {r["query_id"]: [c for c, _ in r["ranking"]] for r in
                          load_jsonl(DATA / "dahr" / "test-200-40-dahr.jsonl")}
                same = all(frozen[q] == rankings[q] for q in rankings)
                if not same or abs(row["dahr_ndcg@10"] - FROZEN_TEST_DAHR_NDCG) > 1e-12:
                    print("STOP: L_full does not reproduce the frozen test run", file=sys.stderr)
                    return 1
                row["reproduces_frozen_test_run"] = True
            results["variants"][f"{split}:{name}"] = row
            print(f"{split} {name}: lex={row['lexicon_size']} drug-anchor="
                  f"{row['drug_anchor_rate']:.4f} nDCG@10={row['dahr_ndcg@10']:.4f} "
                  f"Δ={row['delta_ndcg@10']:+.4f} CI={row['ci95'][0]:+.4f}..{row['ci95'][1]:+.4f}")
    results["script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (OUT / "results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
