from code_runner import prompts


def test_prompts_are_nonempty_strings():
    for name in ("PLANNER_SYSTEM", "CODER_SYSTEM", "RETRY_SYSTEM", "PITFALL_SYSTEM"):
        value = getattr(prompts, name)
        assert isinstance(value, str) and len(value) > 0


def test_coder_prompt_states_block_format():
    for text in (prompts.CODER_SYSTEM, prompts.RETRY_SYSTEM):
        for marker in ("<<<<<<< SEARCH", "=======", ">>>>>>> REPLACE", "```"):
            assert marker in text
        assert "do not add dependencies" in text.lower()


def test_planner_prompt_names_keys():
    for key in ("TARGET_FILES", "CONTEXT_FILES", "TEST_FILES", "TEST_CLASSES", "STEP_PLAN", "JSON"):
        assert key in prompts.PLANNER_SYSTEM


def test_pitfall_prompt():
    assert "Root cause -> Fix" in prompts.PITFALL_SYSTEM
