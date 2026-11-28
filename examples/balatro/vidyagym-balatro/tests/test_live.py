"""Live tests against the real game through the bridge (`pytest -m live`)."""

import pytest

import vidyagym
from vidyagym.gym.qualification import qualify
from vidyagym_balatro.plugin import plugin

pytestmark = pytest.mark.live
ENVIRONMENT = f"{plugin.descriptor.id}/{next(iter(plugin.descriptor.tasks))}"


def test_rollout():
    env = vidyagym.make(ENVIRONMENT)
    try:
        observation, info = env.reset(seed=0)
        assert observation in env.observation_space
        for _ in range(20):
            observation, reward, terminated, truncated, info = env.step(env.action_space.sample())
            assert observation in env.observation_space
            if terminated or truncated:
                break
    finally:
        env.close()


def test_qualifies():
    report = qualify(ENVIRONMENT, validity=False)
    assert report.passed, report.model_dump()


def test_configured_run_is_built():
    """task_kwargs reach the game: deck, stake, jokers, consumables, money, hands, ante and boss."""

    from vidyagym_balatro import catalog

    env = vidyagym.make(ENVIRONMENT, task_kwargs={
        "seed": "TESTSEED", "deck": "b_black", "stake": "red",
        "jokers": [{"key": "j_blueprint", "edition": "negative", "eternal": True}, "j_joker"],
        "consumables": ["c_jupiter"], "vouchers": ["v_grabber"], "dollars": 33, "hands": 6,
        "discards": 2, "ante": 3, "bosses": {3: "bl_hook"},
    })
    try:
        observation, _ = env.reset(seed=0)
        state = observation["state"]
        assert int(state["phase"]) == 1
        assert int(state["stake"]) == 2 and int(state["ante"]) == 3
        assert int(state["dollars"]) == 33 and int(state["discards_left"]) == 2
        assert int(state["joker_count"]) == 2 and int(state["consumable_count"]) == 1
        jokers = [catalog.key_of("centers", int(row[1])) for row in state["jokers"][:2]]
        assert jokers == ["j_blueprint", "j_joker"]
        assert int(state["jokers"][0][4]) == 4 and int(state["jokers"][0][8]) == 1  # negative, eternal
        assert catalog.key_of("blinds", int(state["boss"])) == "bl_hook"
        assert "Black Deck" in observation["text"] and "TESTSEED" in observation["text"]
    finally:
        env.close()
