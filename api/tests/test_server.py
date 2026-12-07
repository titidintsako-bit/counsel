import pytest

from counsel.server import (
    NO_ANSWER,
    THINKING_ROUTES,
    ThinkingStripper,
    apply_model_policy,
    is_reasoning_model,
    should_strip_reasoning,
    strip_reasoning,
)


@pytest.mark.parametrize("route", sorted(THINKING_ROUTES))
def test_thinking_is_off_by_default(route):
    body = apply_model_policy(route, {"model": "qwen3:4b", "messages": []})
    assert body["think"] is False
    assert body["model"] == "qwen3:4b"


def test_explicit_think_is_preserved():
    body = apply_model_policy("api/chat", {"model": "qwen3:4b", "think": True})
    assert body["think"] is True


def test_policy_does_not_mutate_the_caller_payload():
    original = {"model": "qwen3:4b"}
    apply_model_policy("api/chat", original)
    assert "think" not in original


@pytest.mark.parametrize("route", ["api/embeddings", "api/tags", "api/version"])
def test_non_generation_routes_are_untouched(route):
    body = apply_model_policy(route, {"model": "nomic-embed-text", "prompt": "x"})
    assert "think" not in body


def test_non_object_bodies_pass_through():
    assert apply_model_policy("api/chat", ["not", "an", "object"]) == ["not", "an", "object"]


def test_non_generation_model_still_gets_think_false():
    # phi3:mini ignores `think`; sending it is safe and keeps the policy simple.
    body = apply_model_policy("api/generate", {"model": "phi3:mini", "prompt": "hi"})
    assert body["think"] is False


def test_reasoning_before_the_marker_is_dropped():
    stripper = ThinkingStripper()
    assert stripper.feed("Hmm, the user asked") == ""
    assert stripper.feed(" for ok.\n</think>\nok") == "ok"
    assert stripper.closed is True


def test_answer_after_the_marker_is_passed_through():
    stripper = ThinkingStripper()
    stripper.feed("reasoning </think>")
    assert stripper.feed("still the answer") == "still the answer"


def test_blank_lines_after_the_marker_are_dropped():
    stripper = ThinkingStripper()
    assert stripper.feed("reasoning </think>") == ""
    assert stripper.feed("\n\n") == ""
    assert stripper.feed("ok") == "ok"
    assert stripper.feed(" and done") == " and done"


def test_marker_split_across_chunks_still_closes():
    stripper = ThinkingStripper()
    assert stripper.feed("reasoning </th") == ""
    assert stripper.feed("ink>\nthe answer") == "the answer"


def test_reasoning_only_becomes_an_abstain_not_an_answer():
    obj = {"message": {"role": "assistant", "content": ""}, "done": True}
    stripper = ThinkingStripper()
    strip_reasoning({"message": {"role": "assistant", "content": "Hmm"}}, stripper)
    strip_reasoning(obj, stripper)
    assert obj["message"]["content"] == NO_ANSWER
    assert "Hmm" not in obj["message"]["content"]


def test_tool_call_reply_gets_no_abstain_text():
    # A pure tool call writes no marker; injecting the note would put prose
    # alongside tool_calls and confuse the engine.
    obj = {
        "message": {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"function": {"name": "view-screen", "arguments": {}}}],
        },
        "done": True,
    }
    strip_reasoning(obj, ThinkingStripper())
    assert obj["message"]["content"] == ""
    assert obj["message"]["tool_calls"][0]["function"]["name"] == "view-screen"


def test_tool_call_seen_earlier_suppresses_the_note_on_done():
    stripper = ThinkingStripper()
    strip_reasoning(
        {"message": {"content": "", "tool_calls": [{"function": {"name": "view-screen"}}]}},
        stripper,
    )
    obj = {"message": {"role": "assistant", "content": ""}, "done": True}
    strip_reasoning(obj, stripper)
    assert obj["message"]["content"] == ""


def test_generate_responses_are_stripped_too():
    obj = {"response": "reasoning </think>Pretoria", "done": True}
    strip_reasoning(obj, ThinkingStripper())
    assert obj["response"] == "Pretoria"


@pytest.mark.parametrize("model", ["qwen3:4b", "qwen3:8b-q4_K_M"])
def test_qwen3_is_cut(model):
    assert is_reasoning_model(model)


@pytest.mark.parametrize("model", ["phi3:mini", "llama3.1:8b", None])
def test_models_that_never_think_are_not_cut(model):
    # Cutting these would replace a finished answer with the abstain note.
    assert not is_reasoning_model(model)
def test_defaulted_think_on_qwen3_is_stripped():
    # The caller omits `think`, so the policy injects false; the strip follows.
    assert should_strip_reasoning("api/chat", {"model": "qwen3:4b"})


def test_explicit_think_true_is_left_alone():
    assert not should_strip_reasoning("api/chat", {"model": "qwen3:4b", "think": True})


def test_non_reasoning_model_and_other_routes_are_left_alone():
    assert not should_strip_reasoning("api/chat", {"model": "phi3:mini"})
    assert not should_strip_reasoning("api/embeddings", {"model": "qwen3:4b"})


def test_answer_that_closed_immediately_is_clean():
    obj = {"message": {"content": "</think>ok"}, "done": True}
    strip_reasoning(obj, ThinkingStripper())
    assert obj["message"]["content"] == "ok"
