"""Post-hoc exploratory analyses requested by the 2026-10 peer review.

NOT preregistered, NOT confirmatory. Reads frozen runs/qrels; never writes
outside data/processed/vimedaqa-drug-2026-10-11/review-exploratory/.

  python analysis/review_exploratory.py robust   # qrels variants, concentration, error classes 1-3
  python analysis/review_exploratory.py ce       # bge-reranker-v2-m3 on an article-stratified sample
  python analysis/review_exploratory.py review2  # round-2 review: alpha-fusion, CE under occurrence qrels,
                                                 # advisor bootstrap, dev grid flatness (no model calls)
"""

from __future__ import annotations

import json
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vndrugir.eval.metrics import ndcg_at_k, reciprocal_rank  # noqa: E402
from vndrugir.eval.stats import (  # noqa: E402
    aggregate_by_intent, bootstrap_ci, paired_differences, sign_flip_test,
)
from vndrugir.retrieval.dahr import (  # noqa: E402
    build_drug_lexicon, compile_lexicon_pattern, extract_anchors, match_scores,
)
from vndrugir.vimedaqa.data import Chunk, Occurrence, passage_grades  # noqa: E402
from vndrugir.vimedaqa.evaluation import exclude_empty_context_questions  # noqa: E402

DATA = ROOT / "data" / "processed" / "vimedaqa-drug-2026-10-11"
OUT = DATA / "review-exploratory"
CONFIG = "200-40"
CE_MODEL = "BAAI/bge-reranker-v2-m3"
CE_REVISION = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
CE_DEPTH = 20
PER_ARTICLE = 4
SAMPLE_SEED = 2027


def load_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_qrels(path):
    qrels = {}
    with path.open(encoding="utf-8") as f:
        header = f.readline().rstrip("\n").split("\t")
        for line in f:
            row = dict(zip(header, line.rstrip("\n").split("\t")))
            qrels.setdefault(row["query_id"], {})[row["doc_id"]] = int(row["grade"])
    return qrels


def rankings(path):
    return {r["query_id"]: [c for c, _ in r["ranking"]] for r in load_jsonl(path)}


def setup():
    questions = exclude_empty_context_questions(
        [q for q in load_jsonl(DATA / "questions.jsonl") if q["split"] == "test"])
    assert len(questions) == 6885, len(questions)
    chunks = [Chunk(**{k: (int(v) if k in ("start_char", "end_char") else str(v))
                       for k, v in row.items()})
              for row in load_jsonl(DATA / f"chunks-{CONFIG}.jsonl")]
    runs = {
        "bm25": rankings(DATA / "runs" / f"test-{CONFIG}-bm25.jsonl"),
        "dense": rankings(DATA / "runs" / f"test-{CONFIG}-dense.jsonl"),
        "rrf": rankings(DATA / "runs" / f"test-{CONFIG}-hybrid.jsonl"),
        "dahr": rankings(DATA / "dahr" / f"test-{CONFIG}-dahr.jsonl"),
    }
    return questions, chunks, runs


def article_mean(per_q, article_of):
    a = aggregate_by_intent(per_q, {q: article_of[q] for q in per_q})
    return sum(a.values()) / len(a), a


def compare(sys_q, base_q, article_of):
    m_s, a_s = article_mean(sys_q, article_of)
    m_b, a_b = article_mean(base_q, article_of)
    d = paired_differences(a_s, a_b)
    return {"system": m_s, "baseline": m_b, "mean_diff": sum(d) / len(d),
            "ci95": list(bootstrap_ci(d, resamples=10_000, seed=0)),
            "p_sign_flip": sign_flip_test(d, permutations=10_000, seed=0),
            "n_articles": len(d), "n_questions": len(sys_q),
            "articles_up": sum(x > 0 for x in d), "articles_down": sum(x < 0 for x in d)}


def ndcg_all(run, qids, qrels):
    return {q: ndcg_at_k(run[q], qrels.get(q, {}), 10) for q in qids}


def occurrence_qrels(questions, chunks):
    """Same grading rule as the frozen qrels, but over every article that contains the context."""
    by_doc = {}
    for c in chunks:
        by_doc.setdefault(c.document_id, []).append(c)
    occ = {r["question_id"]: r for r in load_jsonl(DATA / "context-occurrences.jsonl")}
    src_only, all_docs = {}, {}
    for q in questions:
        qid = q["question_id"]
        row = occ[qid]
        occs = [Occurrence(o["document_id"], int(o["start_char"]), int(o["end_char"]))
                for o in row["occurrences"]]
        L = len(row["context"])
        src_only[qid] = passage_grades(occs, by_doc, L, q["document_id"])
        g = {}
        for doc in sorted({o.document_id for o in occs}):
            for cid, gr in passage_grades(occs, by_doc, L, doc).items():
                g[cid] = max(g.get(cid, 0), gr)
        all_docs[qid] = g
    return src_only, all_docs


def robust():
    questions, chunks, runs = setup()
    qids = [q["question_id"] for q in questions]
    article_of = {q["question_id"]: q["article_url"] for q in questions}
    frozen = load_qrels(DATA / f"qrels-passage-{CONFIG}.tsv")

    src_only, occ_all = occurrence_qrels(questions, chunks)
    mism = [q for q in qids if src_only[q] != frozen.get(q, {})]
    assert not mism, f"rebuilt source-only qrels differ from frozen on {len(mism)} questions"
    n_cross = sum(1 for q in qids if occ_all[q] != frozen.get(q, {}))

    variants = {
        "frozen_graded": frozen,
        "binary_ge1": {q: {c: 1 for c, g in v.items() if g >= 1} for q, v in frozen.items()},
        "grade2_only": {q: {c: 1 for c, g in v.items() if g == 2} for q, v in frozen.items()},
        "occurrence_all_articles": occ_all,
    }
    out = {"note": "POST-HOC EXPLORATORY (peer review 2026-10); not preregistered; no multiplicity correction",
           "n_questions": len(qids), "questions_with_cross_article_labels_added": n_cross,
           "qrels_variants": {}}
    for name, qr in variants.items():
        nd = {s: ndcg_all(r, qids, qr) for s, r in runs.items()}
        row = {f"{s}_ndcg@10": article_mean(nd[s], article_of)[0] for s in runs}
        row["dahr_vs_rrf"] = compare(nd["dahr"], nd["rrf"], article_of)
        row["rrf_vs_bm25"] = compare(nd["rrf"], nd["bm25"], article_of)
        row["rrf_vs_dense"] = compare(nd["rrf"], nd["dense"], article_of)
        if name != "frozen_graded":
            row["n_questions_with_no_relevant"] = sum(1 for q in qids if not any(qr.get(q, {}).values()))
        out["qrels_variants"][name] = row
    fr = out["qrels_variants"]["frozen_graded"]
    assert abs(fr["dahr_ndcg@10"] - 0.8292302348864116) < 1e-12
    assert abs(fr["rrf_ndcg@10"] - 0.8238677888081789) < 1e-12

    # concentration of the DAHR gain (frozen qrels)
    nd = {s: ndcg_all(runs[s], qids, frozen) for s in ("rrf", "dahr")}
    _, a_d = article_mean(nd["dahr"], article_of)
    _, a_r = article_mean(nd["rrf"], article_of)
    diffs = sorted(((a_d[a] - a_r[a], a) for a in a_d), reverse=True)
    total = sum(d for d, _ in diffs)
    top10 = {a for _, a in diffs[:10]}
    rest_q = [q for q in qids if article_of[q] not in top10]
    out["concentration"] = {
        "total_gain_sum_over_articles": total,
        "share_top10_articles": sum(d for d, _ in diffs[:10]) / total,
        "share_top20_articles": sum(d for d, _ in diffs[:20]) / total,
        "without_top10_articles": compare({q: nd["dahr"][q] for q in rest_q},
                                          {q: nd["rrf"][q] for q in rest_q}, article_of),
        "top10_articles": [{"article_url": a, "diff": d} for d, a in diffs[:10]],
    }

    # Draft01 error classes (1)-(3); success = a grade>=1 passage in the top-10
    def hit(run, q, k=10):
        g = frozen.get(q, {})
        return any(g.get(c, 0) >= 1 for c in run[q][:k])
    c1 = [q for q in qids if hit(runs["bm25"], q) and not hit(runs["dense"], q)]
    c2 = [q for q in qids if hit(runs["dense"], q) and not hit(runs["bm25"], q)]
    c3 = [q for q in qids if (hit(runs["bm25"], q) or hit(runs["dense"], q)) and not hit(runs["rrf"], q)]
    c3_top1 = [q for q in qids if (hit(runs["bm25"], q, 1) or hit(runs["dense"], q, 1)) and not hit(runs["rrf"], q, 1)]
    out["error_classes_draft01"] = {
        "definition": "success = some grade>=1 passage within top-10 (frozen qrels)",
        "class1_bm25_hit_dense_miss": len(c1),
        "class2_dense_hit_bm25_miss": len(c2),
        "class3_component_hit_rrf_miss@10": len(c3),
        "class3b_component_top1_rrf_not_top1": len(c3_top1),
        "both_miss@10": sum(1 for q in qids if not hit(runs["bm25"], q) and not hit(runs["dense"], q)),
        "examples": {"class1": c1[:5], "class2": c2[:5], "class3": c3[:5]},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "robustness.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "concentration"} | {
        "concentration": {k: v for k, v in out["concentration"].items() if k != "top10_articles"}},
        indent=1, ensure_ascii=False))


def sample_questions(questions):
    by_art = {}
    for q in sorted(questions, key=lambda q: q["question_id"]):
        by_art.setdefault(q["article_url"], []).append(q)
    rng = random.Random(SAMPLE_SEED)
    picked = []
    for art in sorted(by_art):
        qs = by_art[art][:]
        rng.shuffle(qs)
        picked.extend(qs[:PER_ARTICLE])
    return picked


def ce():
    import torch
    from sentence_transformers import CrossEncoder

    questions, chunks, runs = setup()
    text = {c.chunk_id: c.indexed_text for c in chunks}
    sample = sample_questions(questions)
    qtext = {q["question_id"]: q["question"] for q in sample}
    pairs = sorted({(q, c) for q in qtext for s in ("rrf", "dahr") for c in runs[s][q][:CE_DEPTH]})
    OUT.mkdir(parents=True, exist_ok=True)
    cache_path = OUT / "ce-scores.jsonl"
    cache = {}
    if cache_path.exists():
        for r in load_jsonl(cache_path):
            cache[(r["qid"], r["cid"])] = r["score"]
    todo = [p for p in pairs if p not in cache]
    print(f"sample={len(sample)} q / {len({q['article_url'] for q in sample})} articles; "
          f"pairs={len(pairs)} cached={len(cache)} todo={len(todo)}", flush=True)
    model = CrossEncoder(CE_MODEL, revision=CE_REVISION, max_length=512)
    tok = model.tokenizer
    todo.sort(key=lambda p: len(tok(qtext[p[0]], text[p[1]])["input_ids"]))
    t0 = time.perf_counter()
    with cache_path.open("a", encoding="utf-8") as f:
        for i in range(0, len(todo), 64):
            chunk = todo[i:i + 64]
            with torch.inference_mode():
                scores = model.predict([(qtext[q], text[c]) for q, c in chunk], batch_size=16)
            for (q, c), s in zip(chunk, scores):
                cache[(q, c)] = float(s)
                f.write(json.dumps({"qid": q, "cid": c, "score": float(s)}) + "\n")
            f.flush()
            done = i + len(chunk)
            el = time.perf_counter() - t0
            print(f"{done}/{len(todo)} pairs {done / el:.2f}/s eta {(len(todo) - done) / (done / el) / 60:.0f} min", flush=True)

    frozen = load_qrels(DATA / f"qrels-passage-{CONFIG}.tsv")
    lexicon = build_drug_lexicon(sorted({c.title for c in chunks}))
    pattern = compile_lexicon_pattern(lexicon)
    ptext = {c.chunk_id: f"{c.title} {c.content}" for c in chunks}

    def rerank_head(run, q, key):
        head = sorted(run[q][:CE_DEPTH], key=key, reverse=True)
        return head + run[q][CE_DEPTH:]

    sysruns = {"rrf": {}, "dahr": {}, "ce@rrf": {}, "ce@dahr": {}, "ce@rrf+drugfirst": {}}
    for q in qtext:
        anchors = extract_anchors(qtext[q], lexicon, lexicon_pattern=pattern)
        sysruns["rrf"][q] = runs["rrf"][q]
        sysruns["dahr"][q] = runs["dahr"][q]
        sysruns["ce@rrf"][q] = rerank_head(runs["rrf"], q, lambda c: cache[(q, c)])
        sysruns["ce@dahr"][q] = rerank_head(runs["dahr"], q, lambda c: cache[(q, c)])
        mdrug = (lambda c: match_scores(anchors, ptext[c])[0]) if anchors.any() else (lambda c: 0.0)
        sysruns["ce@rrf+drugfirst"][q] = rerank_head(runs["rrf"], q, lambda c: (mdrug(c), cache[(q, c)]))
    article_of = {q["question_id"]: q["article_url"] for q in sample}
    qids = list(qtext)
    nd = {s: ndcg_all(r, qids, frozen) for s, r in sysruns.items()}
    mrr = {s: {q: reciprocal_rank(r[q][:10], {d: 1 for d, g in frozen.get(q, {}).items() if g >= 1})
               for q in qids} for s, r in sysruns.items()}
    throughput = (len(todo) / (time.perf_counter() - t0)) if todo else None
    prev_path = OUT / "cross-encoder.json"
    if throughput is None and prev_path.exists():
        throughput = json.loads(prev_path.read_text()).get("ce_throughput_pairs_per_s_cpu")
    out = {"note": "POST-HOC EXPLORATORY (peer review 2026-10); article-stratified sample; not preregistered",
           "model": CE_MODEL, "revision": CE_REVISION, "depth": CE_DEPTH,
           "sample": {"per_article": PER_ARTICLE, "seed": SAMPLE_SEED, "n_questions": len(qids),
                      "n_articles": len(set(article_of.values()))},
           "ce_pairs_scored": len(pairs),
           "ce_throughput_pairs_per_s_cpu": throughput,
           "ndcg@10": {s: article_mean(v, article_of)[0] for s, v in nd.items()},
           "mrr@10": {s: article_mean(v, article_of)[0] for s, v in mrr.items()},
           "comparisons_ndcg@10": {
               "dahr_vs_rrf": compare(nd["dahr"], nd["rrf"], article_of),
               "ce@rrf_vs_rrf": compare(nd["ce@rrf"], nd["rrf"], article_of),
               "ce@rrf_vs_dahr": compare(nd["ce@rrf"], nd["dahr"], article_of),
               "ce@dahr_vs_ce@rrf": compare(nd["ce@dahr"], nd["ce@rrf"], article_of),
               "ce@rrf+drugfirst_vs_ce@rrf": compare(nd["ce@rrf+drugfirst"], nd["ce@rrf"], article_of),
           }}
    (OUT / "cross-encoder.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(out, indent=1, ensure_ascii=False))


def _cluster_bootstrap_question_weighted(sys_q, base_q, article_of, resamples, seed):
    """Advisor protocol: question-weighted mean difference, articles resampled as clusters."""
    import numpy as np
    by_art = {}
    for q in sorted(sys_q):
        by_art.setdefault(article_of[q], []).append(sys_q[q] - base_q[q])
    arts = sorted(by_art)
    sums = np.array([sum(by_art[a]) for a in arts])
    counts = np.array([len(by_art[a]) for a in arts])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arts), size=(resamples, len(arts)))
    boot = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"mean_diff_question_weighted": float(sums.sum() / counts.sum()), "ci95": [float(lo), float(hi)],
            "resamples": resamples, "seed": seed, "n_articles": len(arts), "n_questions": int(counts.sum())}


def review2():
    sys.path.insert(0, str(ROOT / "scripts"))
    from run_exploratory_fusion import linear_fusion

    questions, chunks, runs = setup()
    qids = [q["question_id"] for q in questions]
    qtext = {q["question_id"]: q["question"] for q in questions}
    article_of = {q["question_id"]: q["article_url"] for q in questions}
    frozen = load_qrels(DATA / f"qrels-passage-{CONFIG}.tsv")
    _, occ = occurrence_qrels(questions, chunks)
    qrels_sets = {"frozen_graded": frozen, "occurrence_all_articles": occ}
    lexicon = build_drug_lexicon(sorted({c.title for c in chunks}))
    pattern = compile_lexicon_pattern(lexicon)
    ptext = {c.chunk_id: f"{c.title} {c.content}" for c in chunks}
    anchors = {q: extract_anchors(qtext[q], lexicon, lexicon_pattern=pattern) for q in qids}

    def drug_first(ranked, q):
        if not anchors[q].any():
            return [c for c, _ in ranked]
        return [c for c, _ in sorted(ranked, key=lambda t: (match_scores(anchors[q], ptext[t[0]])[0], t[1]),
                                     reverse=True)]

    raw = {s: {r["query_id"]: [(c, float(x)) for c, x in r["ranking"]]
               for r in load_jsonl(DATA / "runs" / f"test-{CONFIG}-{s}.jsonl")} for s in ("bm25", "dense")}
    fused = {q: linear_fusion(raw["bm25"][q], raw["dense"][q], 0.6) for q in qids}
    sysruns = {"rrf": runs["rrf"], "dahr": runs["dahr"],
               "alpha0.6": {q: [c for c, _ in fused[q]] for q in qids},
               "alpha0.6+drugfirst": {q: drug_first(fused[q], q) for q in qids}}
    out = {"note": "POST-HOC EXPLORATORY (peer review round 2, 2026-10); not preregistered; no multiplicity correction",
           "alpha_fusion": {"definition": "min-max linear fusion, alpha=0.6 selected on dev in research/exploratory-2026-10-19; "
                                          "drugfirst = lexicographic (m_drug, fused score)"}}
    for name, qr in qrels_sets.items():
        nd = {s: ndcg_all(r, qids, qr) for s, r in sysruns.items()}
        out["alpha_fusion"][name] = {
            "ndcg@10": {s: article_mean(v, article_of)[0] for s, v in nd.items()},
            "alpha_vs_rrf": compare(nd["alpha0.6"], nd["rrf"], article_of),
            "alpha_vs_dahr": compare(nd["alpha0.6"], nd["dahr"], article_of),
            "alpha+drugfirst_vs_alpha": compare(nd["alpha0.6+drugfirst"], nd["alpha0.6"], article_of),
        }
    af = out["alpha_fusion"]["frozen_graded"]["ndcg@10"]
    assert abs(af["alpha0.6"] - 0.8485822093351816) < 1e-9, af["alpha0.6"]

    # advisor EXPERIMENT_PROTOCOL: question-weighted mean, document-cluster bootstrap, 5,000 resamples, seed 2027
    nd = {s: ndcg_all(runs[s], qids, frozen) for s in ("rrf", "dahr")}
    out["advisor_bootstrap_dahr_vs_rrf"] = _cluster_bootstrap_question_weighted(
        nd["dahr"], nd["rrf"], article_of, resamples=5_000, seed=2027)

    # CE systems under occurrence qrels (same sample/cache as `ce`; no model calls)
    sample = sample_questions(questions)
    sq = [q["question_id"] for q in sample]
    cache = {(r["qid"], r["cid"]): r["score"] for r in load_jsonl(OUT / "ce-scores.jsonl")}

    def head(run, q, key):
        return sorted(run[q][:CE_DEPTH], key=key, reverse=True) + run[q][CE_DEPTH:]
    ce_runs = {"rrf": {}, "dahr": {}, "ce@rrf": {}, "ce@dahr": {}, "ce@rrf+drugfirst": {}}
    for q in sq:
        a = anchors[q]
        ce_runs["rrf"][q] = runs["rrf"][q]
        ce_runs["dahr"][q] = runs["dahr"][q]
        ce_runs["ce@rrf"][q] = head(runs["rrf"], q, lambda c: cache[(q, c)])
        ce_runs["ce@dahr"][q] = head(runs["dahr"], q, lambda c: cache[(q, c)])
        md = (lambda c: match_scores(a, ptext[c])[0]) if a.any() else (lambda c: 0.0)
        ce_runs["ce@rrf+drugfirst"][q] = head(runs["rrf"], q, lambda c: (md(c), cache[(q, c)]))
    s_art = {q: article_of[q] for q in sq}
    out["cross_encoder_by_qrels"] = {"n_questions": len(sq), "n_articles": len(set(s_art.values())),
                                     "questions_per_article_max": PER_ARTICLE}
    for name, qr in qrels_sets.items():
        nd = {s: ndcg_all(r, sq, qr) for s, r in ce_runs.items()}
        out["cross_encoder_by_qrels"][name] = {
            "ndcg@10": {s: article_mean(v, s_art)[0] for s, v in nd.items()},
            "dahr_vs_rrf": compare(nd["dahr"], nd["rrf"], s_art),
            "ce@rrf_vs_rrf": compare(nd["ce@rrf"], nd["rrf"], s_art),
            "ce@dahr_vs_ce@rrf": compare(nd["ce@dahr"], nd["ce@rrf"], s_art),
            "ce@rrf+drugfirst_vs_ce@rrf": compare(nd["ce@rrf+drugfirst"], nd["ce@rrf"], s_art),
        }
    fz = out["cross_encoder_by_qrels"]["frozen_graded"]["ndcg@10"]
    assert abs(fz["ce@rrf+drugfirst"] - 0.9022633381201659) < 1e-9, fz
    counts = {}
    for q in sq:
        counts[article_of[q]] = counts.get(article_of[q], 0) + 1
    out["cross_encoder_by_qrels"]["articles_with_fewer_than_max"] = sum(v < PER_ARTICLE for v in counts.values())

    # dev grid flatness and dev->test shrinkage
    grid = json.loads((DATA / "dahr" / "dev-grid.json").read_text())
    best = max(s["passage_ndcg@10"] for s in grid["settings"])
    near = [s for s in grid["settings"] if best - s["passage_ndcg@10"] <= 0.001]
    test_stats = json.loads((DATA / "dahr" / "test-stats.json").read_text())
    out["dev_grid"] = {"n_settings": len(grid["settings"]), "best_dev_ndcg@10": best,
                       "n_within_0.001_of_best": len(near),
                       "lambda1_values_within_0.001": sorted({s["lambda1"] for s in near}),
                       "dev_delta_vs_rrf": grid["delta_vs_hybrid"],
                       "test_hd1": test_stats.get("HD1", test_stats.get("hypotheses", {}).get("HD1"))}
    out["anchor_coverage_test"] = {"questions": len(qids),
                                   "with_drug_anchor": sum(1 for q in qids if anchors[q].drug),
                                   "with_any_anchor": sum(1 for q in qids if anchors[q].any())}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "review2.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    {"robust": robust, "ce": ce, "review2": review2}[sys.argv[1]]()
