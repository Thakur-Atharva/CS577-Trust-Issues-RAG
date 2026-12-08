"""Pass A string handling (no GPU)."""

from trust_issues.candidates import ABSTAIN, build_candidate_set, clean_generation, is_abstain, normalize


def test_normalize():
    assert normalize("The Golden Gate Bridge.") == "golden gate bridge"
    assert normalize("Answer: 3,559 people") == "3559 people"


def test_abstain_detection():
    assert is_abstain("Unknown.") and is_abstain("The documents do not say")
    assert not is_abstain("Mahesh Bhatt") and not is_abstain("Nonesuch Records")


def test_clean_generation():
    assert clean_generation('"Mahesh Bhatt."\nBecause ...') == "Mahesh Bhatt"
    assert clean_generation("1. AFL") == "AFL"


def test_candidate_set_without_nli():
    raw = {"solo": ["Mahesh Bhatt", "unknown", "Raj Kapoor"], "full": ["Mahesh Bhatt.", "mahesh bhatt"],
           "list": ["Mahesh Bhatt", "Raj Kapoor"], "closed_book": ["Raj Kapoor"]}
    cs = build_candidate_set("Who directed it?", raw, clusterer=None)
    assert cs.candidates == ["Mahesh Bhatt", "Raj Kapoor", ABSTAIN]
    assert cs.solo == [0, cs.abstain_idx, 1]


def test_redundant_conjunction_is_dropped():
    from trust_issues.candidates import is_redundant_conjunction

    assert is_redundant_conjunction("Mahesh Bhatt, Raj Kapoor", {"mahesh bhatt", "raj kapoor"})
    assert not is_redundant_conjunction("Aguadilla, Puerto Rico", {"aguadilla"})
    assert not is_redundant_conjunction("Raj Kapoor", {"raj kapoor"})
