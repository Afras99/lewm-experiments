from lewm_harness.sizes import EXPECTED, counts


def test_counts_match_plan():
    assert {k: v["total"] for k, v in counts().items()} == EXPECTED
