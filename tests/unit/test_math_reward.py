from lumenrl.rewards.math_reward import compute_score


def test_compute_score_accepts_last_boxed_answer_without_answer_prefix() -> None:
    result = compute_score(
        r"The absolute value is \(\frac{25}{8}\), so \(m+n=33\). \boxed{33}",
        "33",
    )

    assert result == {"score": 1.0, "acc": True, "pred": "33"}


def test_compute_score_accepts_completed_latex_text_answer_label() -> None:
    # Exact final fragment from a completed Qwen3 response; the closing brace
    # belongs to the label, not to the numeric answer.
    response = "### Final Answer\n\n$$\n\\text{Answer: } 533328\n$$"
    assert compute_score(response, "533328") == {
        "score": 1.0, "acc": True, "pred": "533328",
    }


def test_compute_score_text_label_keeps_case_insensitive_marker() -> None:
    assert compute_score(r"\text{answer : } 42", "42")["acc"]


def test_compute_score_text_label_wrong_final_overrides_correct_thinking() -> None:
    response = "<think>Answer: 42\n</think>\n" + r"\text{Answer: } 43"
    assert compute_score(response, "42") == {
        "score": -1.0, "acc": False, "pred": "43",
    }


def test_compute_score_does_not_strip_numeric_answer_braces() -> None:
    assert compute_score(r"\text{Answer: } {42}", "42") == {
        "score": -1.0, "acc": False, "pred": "{42}",
    }


def test_compute_score_does_not_strip_unmatched_numeric_brace() -> None:
    assert compute_score("Answer: }42", "42") == {
        "score": -1.0, "acc": False, "pred": "}42",
    }


def test_compute_score_text_label_preserves_last_marker_priority() -> None:
    response = r"\text{Answer: } 42" + "\nAnswer: 43"
    assert compute_score(response, "42")["pred"] == "43"


def test_compute_score_text_label_does_not_expand_answer_window() -> None:
    response = r"\text{Answer: } 42" + "\n" + "x" * 301
    assert compute_score(response, "42")["pred"] == "[INVALID]"


def test_compute_score_does_not_normalize_wrapped_label_inside_thinking() -> None:
    response = "<think>\n" + r"\text{Answer: } 42" + "\n</think>\nStill explaining."
    assert compute_score(response, "42")["acc"] is False


def test_compute_score_does_not_normalize_wrapped_label_in_unfinished_thinking() -> None:
    response = "<think>\n" + r"\text{Answer: } 42"
    assert compute_score(response, "42")["acc"] is False


def test_compute_score_final_text_label_after_distant_thinking_boundary() -> None:
    response = "<think>earlier reasoning</think>\n" + "x" * 301 + "\n" + r"\text{Answer: } 42"
    assert compute_score(response, "42")["acc"] is True
