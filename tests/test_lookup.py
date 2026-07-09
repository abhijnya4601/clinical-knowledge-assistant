from src.reference_source import lookup


def test_known_interaction_found():
    result = lookup.check_interaction("Warfarin", "Ibuprofen")
    assert result is not None
    assert result.severity == "major"


def test_interaction_lookup_is_order_independent():
    a = lookup.check_interaction("Warfarin", "Ibuprofen")
    b = lookup.check_interaction("ibuprofen", "warfarin")
    assert a.severity == b.severity


def test_unknown_pair_returns_none():
    assert lookup.check_interaction("Warfarin", "Metformin") is None


def test_interactions_for_drug_returns_all_matches():
    hits = lookup.interactions_for_drug("Ibuprofen")
    assert len(hits) >= 3
