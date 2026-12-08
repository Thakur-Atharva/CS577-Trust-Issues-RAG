"""Label leakage guard: method-visible Example carries no label fields."""

from dataclasses import fields

from trust_issues.data import Example, split_dev_test

LABEL_FIELDS = {"gold_answers", "wrong_answers", "doc_types", "doc_answers", "disambig_entity"}


def test_example_has_no_label_fields():
    assert not LABEL_FIELDS & {f.name for f in fields(Example)}


def test_split_is_deterministic_and_disjoint():
    qids = [f"q{i}" for i in range(500)]
    dev1, test1 = split_dev_test(qids, dev_size=100, seed=0)
    dev2, _ = split_dev_test(qids, dev_size=100, seed=0)
    assert dev1 == dev2 and len(dev1) == 100 and not dev1 & test1
