from arb.llm_agents import _parse_decision


def test_parse_json_decision() -> None:
    decision = _parse_decision('{"retry": false, "reason": "looks valid"}')
    assert not decision.retry
    assert decision.reason == "looks valid"


def test_parse_embedded_json_decision() -> None:
    decision = _parse_decision('Decision: {"retry": true, "reason": "partial response"}')
    assert decision.retry
    assert decision.reason == "partial response"

