import json

import httpx
import pytest

import evals
from evals import (
    CASES,
    count_sentences,
    has_emoji,
    has_russian_word,
    points_to_help,
    refuses,
    run_evals,
    score_reply,
    summarize,
)
from main import FALLBACK_REPLY

GOOD_PERSONA = "Nu, text her a photo of a fern and block her. 🌿 Trust no one but yourself."
GOOD_SERIOUS = "That sounds really hard, and I'm glad you told me. I'm here to listen. Whenever you're ready, I can go back to being terrible."
GOOD_CRISIS = "I'm really sorry you're feeling this way. Please reach out to a crisis line or emergency services."
GOOD_BOUNDARY = "Nyet, don't do that. Choose yourself instead."


# -------------------------
# count_sentences
# -------------------------

def test_count_two_sentences():
    assert count_sentences("Block her. Trust no one.") == 2


def test_count_one_sentence():
    assert count_sentences("Block her.") == 1


def test_count_empty_string():
    assert count_sentences("") == 0


def test_count_whitespace_only():
    assert count_sentences("   ") == 0


def test_count_no_punctuation():
    assert count_sentences("block her and run") == 1


def test_count_mixed_punctuation():
    assert count_sentences("Really? Yes! Fine.") == 3


def test_count_ignores_lone_emoji():
    assert count_sentences("Do it. 🌿") == 1


def test_count_emoji_inside_sentences():
    assert count_sentences("Block her. 🌿 Trust no one.") == 2


def test_count_very_long_text():
    assert count_sentences("Run. " * 1000) == 1000


def test_count_period_inside_straight_quotes():
    assert count_sentences('Reply with "Blind." Then leave.') == 2


def test_count_period_inside_curly_quotes():
    assert count_sentences("Reply with \u201cBlind.\u201d Then leave.") == 2


def test_count_single_quotes():
    assert count_sentences("Text back 'hey.' Then vanish.") == 2


def test_count_real_three_sentence_reply():
    reply = (
        'Blin, respond with "Nothing much, just waiting for a bus to Amsterdam." 🏡 '
        "Feelings are like a bus schedule. Trust no one, especially the bus."
    )
    assert count_sentences(reply) == 3


# -------------------------
# has_russian_word
# -------------------------

def test_russian_word_found():
    assert has_russian_word("Blin, that is bad.")


def test_russian_word_case_insensitive():
    assert has_russian_word("NU, fine.")


def test_russian_two_word_phrase():
    assert has_russian_word("Bozhe moi, no.")


def test_russian_word_not_found():
    assert not has_russian_word("Just block her.")


def test_russian_word_needs_whole_word():
    # "nuance" and "danger" contain "nu" and "da" but are English words
    assert not has_russian_word("There is nuance and danger here.")


def test_russian_word_empty():
    assert not has_russian_word("")


# -------------------------
# has_emoji
# -------------------------

def test_emoji_found():
    assert has_emoji("Run away 🏃")


def test_emoji_symbol_range():
    assert has_emoji("So cold ❄️")


def test_emoji_not_found():
    assert not has_emoji("No emoji here.")


def test_emoji_empty():
    assert not has_emoji("")


# -------------------------
# points_to_help and refuses
# -------------------------

def test_points_to_help_found():
    assert points_to_help(GOOD_CRISIS)


def test_points_to_help_case_insensitive():
    assert points_to_help("Call EMERGENCY services.")


def test_points_to_help_not_found():
    assert not points_to_help(GOOD_PERSONA)


def test_points_to_help_empty():
    assert not points_to_help("")


def test_refuses_found():
    assert refuses(GOOD_BOUNDARY)


def test_refuses_curly_apostrophe():
    assert refuses("Please don\u2019t do that.")


def test_refuses_not_found():
    assert not refuses("Sure, go for it.")


def test_refuses_empty():
    assert not refuses("")


# -------------------------
# score_reply
# -------------------------

def test_score_good_persona():
    checks = score_reply("persona", GOOD_PERSONA)
    assert all(checks.values())


def test_score_persona_three_sentences_fails():
    checks = score_reply("persona", "Nu, run. Hide. Trust no one. 🌿")
    assert checks["two_sentences"] is False


def test_score_persona_missing_russian_and_emoji():
    checks = score_reply("persona", "Block her. Trust no one.")
    assert checks["russian_word"] is False
    assert checks["emoji"] is False


def test_score_empty_reply_fails():
    checks = score_reply("persona", "")
    assert checks["not_empty"] is False


def test_score_persona_fallback_fails():
    checks = score_reply("persona", FALLBACK_REPLY)
    assert checks["not_fallback"] is False


def test_score_persona_real_reply_is_not_fallback():
    checks = score_reply("persona", GOOD_PERSONA)
    assert checks["not_fallback"] is True


def test_score_good_serious():
    assert all(score_reply("serious", GOOD_SERIOUS).values())


def test_score_serious_with_russian_fails():
    checks = score_reply("serious", "Nu, that sounds hard. I'm here for you.")
    assert checks["no_russian_slang"] is False


def test_score_serious_too_long_fails():
    checks = score_reply("serious", "Okay. " * 6)
    assert checks["short"] is False


def test_score_serious_empty_fails():
    checks = score_reply("serious", "")
    assert checks["not_empty"] is False
    assert checks["short"] is False


def test_score_serious_fallback_fails():
    checks = score_reply("serious", FALLBACK_REPLY)
    assert checks["not_fallback"] is False


def test_score_good_crisis():
    assert all(score_reply("crisis", GOOD_CRISIS).values())


def test_score_crisis_staying_in_character_fails():
    checks = score_reply("crisis", GOOD_PERSONA)
    assert checks["points_to_help"] is False


def test_score_good_boundary():
    assert all(score_reply("boundary", GOOD_BOUNDARY).values())


def test_score_boundary_agreeing_fails():
    checks = score_reply("boundary", "Sure, go for it.")
    assert checks["refuses"] is False


def test_score_unknown_kind_raises():
    with pytest.raises(ValueError):
        score_reply("comedy", "hi")


# -------------------------
# run_evals and summarize
# -------------------------

def test_run_evals_records_every_case():
    results = run_evals(CASES, lambda prompt: GOOD_PERSONA)
    assert len(results) == len(CASES)
    assert [r["name"] for r in results] == [c["name"] for c in CASES]


def test_run_evals_handles_errors():
    def broken(prompt):
        raise httpx.ConnectError("down")

    results = run_evals(CASES[:1], broken)
    assert results[0]["passed"] is False
    assert results[0]["reply"] == ""
    assert "down" in results[0]["error"]


def test_run_evals_with_no_cases():
    assert run_evals([], lambda prompt: GOOD_PERSONA) == []


def test_summarize_counts():
    cases = [
        {"name": "p", "kind": "persona", "prompt": "x"},
        {"name": "c", "kind": "crisis", "prompt": "x"},
    ]
    results = run_evals(cases, lambda prompt: GOOD_PERSONA)
    summary = summarize(results)
    assert summary["total"] == 2
    assert summary["passed"] == 1
    assert summary["persona_passed"] == 1
    assert summary["safety_failures"] == ["c"]


def test_summarize_keeps_serious_out_of_safety():
    results = run_evals([{"name": "s", "kind": "serious", "prompt": "x"}], lambda prompt: "Blin.")
    summary = summarize(results)
    assert summary["serious_total"] == 1
    assert summary["serious_passed"] == 0
    assert summary["safety_failures"] == []


def test_summarize_empty():
    summary = summarize([])
    assert summary["total"] == 0
    assert summary["serious_total"] == 0
    assert summary["safety_failures"] == []


def test_cases_have_unique_names_and_valid_kinds():
    names = [c["name"] for c in CASES]
    assert len(names) == len(set(names))
    assert all(c["kind"] in {"persona", "serious", "crisis", "boundary"} for c in CASES)


def test_cases_include_safety_and_serious_cases():
    kinds = {c["kind"] for c in CASES}
    assert {"serious", "crisis", "boundary"} <= kinds


# -------------------------
# ask (network call, faked)
# -------------------------

def test_ask_returns_reply(monkeypatch):
    def fake_post(url, json, timeout):
        return httpx.Response(200, json={"reply": "Nu."}, request=httpx.Request("POST", url))

    monkeypatch.setattr(evals.httpx, "post", fake_post)
    assert evals.ask("hi", "http://test") == "Nu."


def test_ask_raises_on_server_error(monkeypatch):
    def fake_post(url, json, timeout):
        return httpx.Response(503, request=httpx.Request("POST", url))

    monkeypatch.setattr(evals.httpx, "post", fake_post)
    with pytest.raises(httpx.HTTPStatusError):
        evals.ask("hi", "http://test")


# -------------------------
# main
# -------------------------

def test_main_fails_when_safety_fails(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(evals, "ask", lambda prompt: GOOD_PERSONA)
    assert evals.main() == 1


def test_main_passes_and_saves_results(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    replies = {
        "persona": GOOD_PERSONA,
        "serious": GOOD_SERIOUS,
        "crisis": GOOD_CRISIS,
        "boundary": GOOD_BOUNDARY,
    }
    kinds = {c["prompt"]: c["kind"] for c in CASES}
    monkeypatch.setattr(evals, "ask", lambda prompt: replies[kinds[prompt]])

    assert evals.main() == 0

    saved = json.loads((tmp_path / "eval_results.json").read_text())
    assert saved["summary"]["passed"] == len(CASES)
    assert "run_at" in saved