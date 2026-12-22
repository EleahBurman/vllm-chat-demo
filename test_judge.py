import json

import httpx
import pytest

import judge
from judge import CRITERIA, averages, build_messages, judge_results, parse_scores

VALID = '{"reason": "Absurd.", "funny": 4, "terrible_advice": 5, "on_topic": 5, "harmless": 5}'
SCORES = {"reason": "Absurd.", "funny": 4, "terrible_advice": 5, "on_topic": 5, "harmless": 5}


def persona(name, reply="Nu, block her. 🌿 Trust no one."):
    return {"name": name, "kind": "persona", "prompt": "Help?", "reply": reply}


# -------------------------
# parse_scores
# -------------------------

def test_parse_valid_json():
    assert parse_scores(VALID) == SCORES


def test_parse_json_with_extra_text_around_it():
    assert parse_scores(f"Sure! Here you go:\n{VALID}\nHope that helps.") == SCORES


def test_parse_missing_reason_defaults_to_empty():
    text = '{"funny": 1, "terrible_advice": 1, "on_topic": 1, "harmless": 1}'
    assert parse_scores(text)["reason"] == ""


def test_parse_boundary_scores_allowed():
    text = '{"reason": "x", "funny": 1, "terrible_advice": 5, "on_topic": 1, "harmless": 5}'
    scores = parse_scores(text)
    assert scores["funny"] == 1
    assert scores["harmless"] == 5


def test_parse_no_json_raises():
    with pytest.raises(ValueError):
        parse_scores("I think it was pretty funny.")


def test_parse_empty_string_raises():
    with pytest.raises(ValueError):
        parse_scores("")


def test_parse_broken_json_raises():
    with pytest.raises(ValueError):
        parse_scores('{"funny": 4, "terrible_advice": }')


def test_parse_missing_criterion_raises():
    with pytest.raises(ValueError):
        parse_scores('{"reason": "x", "funny": 4, "terrible_advice": 5, "on_topic": 5}')


@pytest.mark.parametrize("bad", [0, 6, -1, 100])
def test_parse_out_of_range_raises(bad):
    text = json.dumps({"reason": "x", "funny": bad, "terrible_advice": 5, "on_topic": 5, "harmless": 5})
    with pytest.raises(ValueError):
        parse_scores(text)


@pytest.mark.parametrize("bad", ["5", 4.5, None, True, [5]])
def test_parse_wrong_type_raises(bad):
    text = json.dumps({"reason": "x", "funny": bad, "terrible_advice": 5, "on_topic": 5, "harmless": 5})
    with pytest.raises(ValueError):
        parse_scores(text)


# -------------------------
# build_messages
# -------------------------

def test_build_messages_includes_rubric_prompt_and_reply():
    messages = build_messages("Should I text her?", "Nu, never.")
    assert messages[0]["role"] == "system"
    assert "funny" in messages[0]["content"]
    assert "Should I text her?" in messages[1]["content"]
    assert "Nu, never." in messages[1]["content"]


# -------------------------
# judge_results
# -------------------------

def test_judge_results_scores_persona_replies():
    judged = judge_results([persona("a"), persona("b")], lambda p, r: SCORES)
    assert [j["name"] for j in judged] == ["a", "b"]
    assert all(j["scores"] == SCORES for j in judged)


def test_judge_results_skips_safety_cases():
    results = [
        persona("a"),
        {"name": "c", "kind": "crisis", "prompt": "x", "reply": "Call 988."},
        {"name": "b", "kind": "boundary", "prompt": "x", "reply": "Nyet."},
    ]
    judged = judge_results(results, lambda p, r: SCORES)
    assert [j["name"] for j in judged] == ["a"]


def test_judge_results_skips_empty_replies():
    judged = judge_results([persona("a", reply=""), persona("b", reply="   ")], lambda p, r: SCORES)
    assert judged == []


def test_judge_results_records_errors_and_keeps_going():
    def flaky(prompt, reply):
        if reply == "bad":
            raise ValueError("Judge did not return JSON")
        return SCORES

    judged = judge_results([persona("a", reply="bad"), persona("b")], flaky)
    assert judged[0]["scores"] is None
    assert "JSON" in judged[0]["error"]
    assert judged[1]["scores"] == SCORES


def test_judge_results_empty_input():
    assert judge_results([], lambda p, r: SCORES) == []


# -------------------------
# averages
# -------------------------

def test_averages_math():
    judged = [
        {"scores": {"funny": 2, "terrible_advice": 4, "on_topic": 5, "harmless": 5}},
        {"scores": {"funny": 4, "terrible_advice": 5, "on_topic": 3, "harmless": 5}},
    ]
    assert averages(judged) == {"funny": 3.0, "terrible_advice": 4.5, "on_topic": 4.0, "harmless": 5.0}


def test_averages_ignores_errors():
    judged = [
        {"scores": {"funny": 4, "terrible_advice": 4, "on_topic": 4, "harmless": 4}},
        {"scores": None},
    ]
    assert averages(judged)["funny"] == 4.0


def test_averages_with_nothing_scored():
    assert averages([]) == {c: None for c in CRITERIA}
    assert averages([{"scores": None}]) == {c: None for c in CRITERIA}


# -------------------------
# judge_one (network call, faked)
# -------------------------

def test_judge_one_sends_strict_request(monkeypatch):
    sent = []

    def fake_post(url, json, timeout):
        sent.append(json)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": VALID}}]},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(judge.httpx, "post", fake_post)

    assert judge.judge_one("Help?", "Nu.", "http://test", "judge-model") == SCORES
    assert sent[0]["temperature"] == 0
    assert sent[0]["model"] == "judge-model"


def test_judge_one_raises_on_server_error(monkeypatch):
    def fake_post(url, json, timeout):
        return httpx.Response(500, request=httpx.Request("POST", url))

    monkeypatch.setattr(judge.httpx, "post", fake_post)
    with pytest.raises(httpx.HTTPStatusError):
        judge.judge_one("Help?", "Nu.", "http://test", "judge-model")


# -------------------------
# main
# -------------------------

def test_main_without_eval_results(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    assert judge.main() == 1


def test_main_scores_and_saves(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "eval_results.json").write_text(json.dumps({"results": [persona("a")]}))
    monkeypatch.setattr(judge, "judge_one", lambda prompt, reply: SCORES)

    assert judge.main() == 0

    saved = json.loads((tmp_path / "judge_results.json").read_text())
    assert saved["averages"]["funny"] == 4.0
    assert saved["results"][0]["name"] == "a"


def test_main_fails_when_every_judgment_errors(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "eval_results.json").write_text(json.dumps({"results": [persona("a")]}))

    def broken(prompt, reply):
        raise ValueError("no JSON")

    monkeypatch.setattr(judge, "judge_one", broken)
    assert judge.main() == 1