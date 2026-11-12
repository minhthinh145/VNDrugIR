"""Unit tests for DAHR (prereg 2026-10-22-fjcai-dahr §2) — synthetic only."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vndrugir.retrieval.dahr import (
    Anchors,
    build_drug_lexicon,
    extract_anchors,
    match_scores,
    rerank,
)


def test_lexicon_alias_and_prefix():
    titles = [
        "Thuốc Acarbose (Glucobay): Công dụng, liều dùng và tác dụng phụ",
        "Những điều cần biết về thuốc ACC 200",
        "Acemol 325 mg là thuốc gì? Công dụng và liều dùng",
    ]
    lex = set(build_drug_lexicon(titles))
    assert "acarbose" in lex
    assert "glucobay" in lex
    assert "acc 200" in lex
    assert "acemol 325 mg" in lex
    assert "acemol" in lex  # trailing strength removed
    assert "nhung dieu can biet ve thuoc acc 200" not in lex


def test_lexicon_drops_numeric_and_short():
    lex = set(build_drug_lexicon(["Thuốc AB", "Thuốc 123 45: x", "Thuốc OK"]))
    assert "ab" not in lex
    assert not any(e.isnumeric() for e in lex)
    assert "123 45" not in lex
    assert "ok" not in lex


def test_anchors_longer_match_wins():
    lex = build_drug_lexicon(["Thuốc Acemol 325 mg là thuốc gì?"])
    a = extract_anchors("Acemol 325 mg uống có tốt không?", lex)
    assert a.drug == frozenset({"acemol 325 mg"})  # not also "acemol"


def test_anchors_strength_and_unit():
    lex = build_drug_lexicon(["Thuốc Paracetamol"])
    a = extract_anchors("Paracetamol 500mg uống mấy viên?", lex)
    assert a.drug == frozenset({"paracetamol"})
    assert "500 mg" in a.strength
    assert "mg" in a.unit


def test_unit_without_number_and_word_boundary():
    a = extract_anchors("Thuốc gì chứa mg trong thành phần?", ())
    assert "mg" in a.unit
    a2 = extract_anchors("Bệnh gan có nên uống thuốc?", ())
    assert "g" not in a2.unit  # 'g' inside 'gan' must not match
    a3 = extract_anchors("Dung dịch 5% bôi ngoài da", ())
    assert "%" in a3.unit


def test_match_scores_fraction():
    anchors = Anchors(
        frozenset({"acarbose", "glucobay"}), frozenset(), frozenset()
    )
    text = "Thuốc Acarbose (Glucobay): dùng điều trị đái tháo đường."
    assert match_scores(anchors, text) == (1.0, 0.0, 0.0)
    partial = Anchors(frozenset({"acarbose", "metformin"}),
                      frozenset(), frozenset())
    assert match_scores(partial, text)[0] == 0.5


def test_rerank_no_anchor_returns_input():
    ranking = [("a:0", 0.03), ("b:0", 0.02), ("c:0", 0.01)]
    out = rerank(ranking, Anchors(frozenset(), frozenset(), frozenset()),
                 {"a:0": "x"}, (0.01, 0.01, 0.01))
    assert out == ranking


def test_rerank_zero_lambda_keeps_order():
    anchors = Anchors(frozenset({"acarbose"}), frozenset(), frozenset())
    texts = {"a:0": "acarbose", "b:0": "nothing", "c:0": "acarbose"}
    ranking = [("a:0", 0.03), ("b:0", 0.02), ("c:0", 0.01)]
    out = rerank(ranking, anchors, texts, (0.0, 0.0, 0.0))
    assert [c for c, _ in out] == ["a:0", "b:0", "c:0"]


def test_rerank_tie_stability():
    anchors = Anchors(frozenset({"acarbose"}), frozenset(), frozenset())
    texts = {"a:0": "acarbose", "b:0": "acarbose", "c:0": "none"}
    # b boosted 0.01->0.02 ties unboosted c 0.02; c was first in input
    ranking = [("a:0", 0.02), ("c:0", 0.02), ("b:0", 0.01)]
    out = rerank(ranking, anchors, texts, (0.01, 0, 0))
    assert [c for c, _ in out] == ["a:0", "c:0", "b:0"]


def test_strength_matching_passage_promoted():
    anchors = Anchors(frozenset(), frozenset({"325 mg"}), frozenset())
    texts = {"a:0": "Acemol: công dụng chung", "b:0": "Acemol 325 mg viên"}
    ranking = [("a:0", 0.02), ("b:0", 0.01)]
    out = rerank(ranking, anchors, texts, (0, 0.03, 0))
    assert out[0][0] == "b:0"


def test_anchor_stats_semantic_query():
    a = extract_anchors("Cách phòng bệnh cảm cúm mùa?", ())
    assert not a.any()


def test_strength_set_membership():
    # A1: "325 mg" matches "325mg" (same expression) but not "3250 mg"
    anchors = Anchors(frozenset(), frozenset({"325 mg"}), frozenset())
    assert match_scores(anchors, "Acemol viên 325mg dùng uống")[1] == 1.0
    assert match_scores(anchors, "Thuốc 3250 mg hàm lượng")[1] == 0.0


def test_lexicon_capitalised_runs():
    lex = set(build_drug_lexicon([
        "Những điều cần biết về kháng sinh Clindamycin",
        "Bạn biết gì về thuốc ho, long đờm Cedipect F?",
        "Tạm biệt sẹo và thâm mụn với gel Contractubex",
    ]))
    assert "clindamycin" in lex
    assert "cedipect f" in lex
    assert "contractubex" in lex
    # run starting at the first title token is excluded from A2 runs:
    # "Thuốc Acarbose" as a whole phrase must not be added
    lex2 = set(build_drug_lexicon(["Thuốc Acarbose (Glucobay)"]))
    assert "thuoc acarbose" not in lex2
    assert "acarbose" in lex2


def test_lexicon_run_diacritic_filter():
    # A2b: accented runs like "Công Dụng", "Cách Dùng" are not drug anchors
    lex = set(build_drug_lexicon(["Thuốc Acarbose: Công Dụng, Cách Dùng"]))
    assert "cong dung" not in lex
    assert "cach dung" not in lex
    assert "cong" not in lex and "dung" not in lex
    # ascii drug name after accented generic words still qualifies
    lex2 = set(build_drug_lexicon(
        ["Những điều cần biết về kháng sinh Clindamycin"]))
    assert "clindamycin" in lex2


def test_lexicon_df_filter():
    # A4: entry in ≥15 distinct titles dropped; 14 titles kept
    titles = [f"Thuốc trị sẹo Xmark loại {i}" for i in range(15)]
    assert "xmark" not in set(build_drug_lexicon(titles))
    titles = [f"Thuốc trị sẹo Xmark loại {i}" for i in range(14)]
    assert "xmark" in set(build_drug_lexicon(titles))


def test_lexicon_a6_run_ends_at_punctuation():
    # A6: "Cebraton:" ends the run → "cebraton", never "cebraton: cong"
    lex = set(build_drug_lexicon(["Thuốc Cebraton: Công dụng gì"]))
    assert "cebraton" in lex
    assert "cebraton: cong" not in lex


def test_lexicon_a6_registration_mark_removed():
    lex = set(build_drug_lexicon(["Thuốc Acecyst® là gì?"]))
    assert "acecyst" in lex
    assert "acecyst®" not in lex and "acecyst" in lex


def test_lexicon_a6_stop_list_and_token_cap():
    lex = set(build_drug_lexicon(["Thuốc Corticoid", "Thuốc Steroid"]))
    assert "corticoid" not in lex and "steroid" not in lex
    long_name = set(build_drug_lexicon(
        ["Bạn biết gì về thuốc bôi da Dermovate"]))
    assert "ban biet gi ve thuoc" not in long_name  # >4 tokens dropped


def test_lexicon_a6_extra_prefixes():
    lex = set(build_drug_lexicon(["Kháng sinh Amoxicillin Brawn: công dụng"]))
    assert "amoxicillin brawn" in lex
    lex2 = set(build_drug_lexicon(["Gel Contractubex: dùng trị sẹo"]))
    assert "contractubex" in lex2


def test_unit_alias_extraction():
    a = extract_anchors("Uống 500 UI có sao không?", ())
    assert "iu" in a.unit and "ui" not in a.unit
    a2 = extract_anchors("Liều 2 µg mỗi ngày", ())
    assert "mcg" in a2.unit and "g" not in a2.unit  # N6/A9: µ excluded
    a3 = extract_anchors("Liều 5 \u03bcg mỗi ngày", ())  # Greek mu U+03BC
    assert "mcg" in a3.unit and "g" not in a3.unit
    # passage side: "ui" in passage satisfies "iu" anchor
    anchors = Anchors(frozenset(), frozenset(), frozenset({"iu"}))
    assert match_scores(anchors, "Thuốc 500 UI tiêm")[2] == 1.0


def test_lexicon_a9_alias_split():
    # A9: parenthesised multi-ingredient aliases split at "," and "+"
    lex = set(build_drug_lexicon(
        ["Thuốc Augmentin (Amoxicillin, acid clavulanic): công dụng"]))
    assert "amoxicillin" in lex and "acid clavulanic" in lex
    assert "amoxicillin, acid clavulanic" not in lex
    lex2 = set(build_drug_lexicon(
        ["Thuốc Toplexil (Oxomemazine + Guaifenesin): công dụng"]))
    assert "oxomemazine" in lex2 and "guaifenesin" in lex2


def test_lexicon_pattern_equivalence():
    lex = build_drug_lexicon([
        "Thuốc Acarbose (Glucobay): Công dụng",
        "Thuốc Acemol 325 mg là thuốc gì?",
        "Gel Contractubex trị sẹo",
    ])
    from vndrugir.retrieval.dahr import compile_lexicon_pattern
    pat = compile_lexicon_pattern(lex)
    for q in ["Acemol 325 mg uống?", "Glucobay và acarbose khác nhau?",
              "Contractubex bôi sẹo", "Thuốc cảm"]:
        assert extract_anchors(q, lex) == extract_anchors(
            q, lex, lexicon_pattern=pat)
    # N3: overlapping entries — every start position must be tried
    lex2 = ("alpha beta", "beta gamma", "amoxicillin", "amoxicillin domesco")
    pat2 = compile_lexicon_pattern(lex2)
    q2 = "dung alpha beta gamma va amoxicillin domesco"
    assert extract_anchors(q2, lex2) == extract_anchors(
        q2, lex2, lexicon_pattern=pat2)
    assert extract_anchors(q2, lex2).drug == frozenset(
        {"alpha beta", "beta gamma", "amoxicillin domesco"})


def test_rerank_missing_chunk_raises():
    import pytest
    anchors = Anchors(frozenset({"x"}), frozenset(), frozenset())
    with pytest.raises(KeyError):
        rerank([("missing:0", 0.01)], anchors, {}, (0.01, 0, 0))
