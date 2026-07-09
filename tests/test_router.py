from src.routing.router import _heuristic_route


def test_heuristic_routes_interaction_question_to_drug_reference():
    decision = _heuristic_route("Is there an interaction between Warfarin and Ibuprofen?")
    assert "drug_reference" in decision.sources


def test_heuristic_routes_patient_question_to_patient_db():
    decision = _heuristic_route("What medications is patient P00002 taking?")
    assert "patient_db" in decision.sources


def test_heuristic_defaults_to_guidelines():
    decision = _heuristic_route("What are the symptoms of the common cold?")
    assert decision.sources == ["guidelines"]
