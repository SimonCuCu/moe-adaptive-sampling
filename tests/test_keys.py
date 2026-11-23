import pytest

from moe_adaptive_sampling.keys import (
    make_question_id,
    make_sample_key,
    make_trace_key,
    parse_sample_key,
    parse_trace_key,
    stable_seed,
)


def test_sample_keys_distinguish_source():
    qid = make_question_id("gsm8k", "test", 17)
    assert make_sample_key(qid, "pool", 0) != make_sample_key(qid, "greedy", 0)
    assert parse_sample_key(make_sample_key(qid, "pool", 3)) == (qid, "pool", 3)


def test_trace_keys_distinguish_kind_and_source_sample():
    qid = "gsm8k/test/17"
    keys = {
        make_trace_key(qid, "prompt"),
        make_trace_key(qid, "prompt_response", make_sample_key(qid, "pool", 0)),
        make_trace_key(qid, "prompt_response", make_sample_key(qid, "greedy", 0)),
    }
    assert len(keys) == 3
    sk = make_sample_key(qid, "pool", 0)
    assert parse_trace_key(make_trace_key(qid, "prompt_response", sk)) == (qid, "prompt_response", sk)
    assert parse_trace_key(make_trace_key(qid, "prompt")) == (qid, "prompt", None)


def test_invalid_keys():
    with pytest.raises(ValueError):
        make_sample_key("a#b", "pool", 0)
    with pytest.raises(ValueError):
        make_sample_key("q", "other", 0)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        make_trace_key("q1", "prompt_response", make_sample_key("q2", "pool", 0))
    with pytest.raises(ValueError):
        make_trace_key("q1", "prompt_response")


def test_stable_seed():
    assert stable_seed(1, "q") == stable_seed(1, "q")
    assert stable_seed(1, "q") != stable_seed(2, "q")
    assert stable_seed(1, "q") != stable_seed(1, "r")
    assert stable_seed(None, "q") is None
