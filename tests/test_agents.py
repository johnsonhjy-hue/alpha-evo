from alpha_evo.agents.llm_client import MockLLMClient, load_prompt


def test_packaged_prompt_is_available():
    prompt = load_prompt("verify", {"hypothesis": "h", "semantic_description": "s", "expression": "$close"})
    assert "Hypothesis: h" in prompt


def test_mock_mutation_extracts_trajectory_json():
    client = MockLLMClient(model="mock")
    result = client.complete_json(
        'Mutate this trajectory:\n{"hypothesis": "reversal", "expression": "RANK(-$close)"}\nReturn JSON.',
        "mutation",
    )
    assert result["expression"] == "TS_MEAN(RANK(-$close),3)"
