from src.eval.metrics import citation_coverage, must_mention_score, retrieval_precision_recall, routing_accuracy


def test_retrieval_precision_recall_perfect_match():
    result = retrieval_precision_recall(["a", "b"], ["a", "b"])
    assert result == {"precision": 1.0, "recall": 1.0}


def test_retrieval_precision_recall_partial_match():
    result = retrieval_precision_recall(["a", "b", "c"], ["a", "z"])
    assert result["precision"] == 1 / 3
    assert result["recall"] == 0.5


def test_routing_accuracy_exact_match():
    assert routing_accuracy(["guidelines"], ["guidelines"]) == 1.0


def test_routing_accuracy_partial_overlap():
    score = routing_accuracy(["guidelines", "patient_db"], ["guidelines"])
    assert 0 < score < 1


def test_citation_coverage_counts_cited_sentences():
    answer = "Sodium should be limited [guidelines:1]. This is uncited."
    coverage = citation_coverage(answer)
    assert coverage == 0.5


def test_must_mention_score():
    assert must_mention_score("Limit sodium and exercise regularly.", ["sodium", "exercise"]) == 1.0
    assert must_mention_score("Limit sodium.", ["sodium", "exercise"]) == 0.5
