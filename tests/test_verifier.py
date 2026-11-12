import pytest

from vndrugir.rag.verifier import extract_verifiable_sentences, verify_answer


def test_sentence_splitting_and_citation_stripping() -> None:
    sentences = extract_verifiable_sentences(
        "One[1]. Two[2]!\nThree?",
        question="What?",
    )

    assert sentences == ["One.", "Two!", "Three?"]


def test_question_syllables_are_removed_before_containment() -> None:
    result = verify_answer(
        answer="Thuốc X có tác dụng giảm đau.",
        question="Thuốc X có tác dụng gì?",
        passages=["giảm đau"],
        tau=0.9,
    )

    assert result["answer_support"] == 1.0
    assert not result["verifier_abstain"]


def test_sentence_support_uses_set_containment() -> None:
    result = verify_answer(
        answer="Thuốc làm giảm đau.",
        question="Thuốc có tác dụng gì?",
        passages=["giảm đau"],
        tau=0.0,
    )

    assert result["answer_support"] == pytest.approx(2 / 3)


def test_numeric_check_requires_verbatim_number_in_passages() -> None:
    result = verify_answer(
        answer="Liều là 20 mg.",
        question="Liều dùng thế nào?",
        passages=["Liều là 120 mg."],
        tau=0.0,
    )

    assert not result["numeric_ok"]
    assert result["verifier_abstain"]


def test_numeric_check_can_be_disabled_for_ablation() -> None:
    result = verify_answer(
        answer="Liều là 20 mg.",
        question="Liều dùng thế nào?",
        passages=["Liều là 10 mg."],
        tau=0.0,
        check_numbers=False,
    )

    assert result["numeric_ok"]
    assert not result["verifier_abstain"]


def test_empty_answer_has_no_evidence_to_verify() -> None:
    result = verify_answer(
        answer="",
        question="Thuốc?",
        passages=[],
        tau=1.0,
    )

    assert result["answer_support"] == 1.0
    assert result["numeric_ok"]
    assert not result["verifier_abstain"]


def test_v1_abstention_sentence_is_skipped() -> None:
    result = verify_answer(
        answer="Không đủ thông tin trong tài liệu để trả lời. [1]",
        question="Thuốc này có tác dụng gì?",
        passages=["Thông tin về liều dùng."],
        tau=0.5,
        original_final_abstain=True,
    )

    assert result["kept_sentences"] == []
    assert result["answer_support"] == 1.0
    assert not result["verifier_abstain"]
    assert result["final_abstain"]
