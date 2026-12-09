import io
import json

import pytest

from run_benchmark import metrics_for_response, parse_json, read_stream


@pytest.mark.parametrize("raw", ['{"a":1,"a":2}', '{"x":NaN}', '{"x":1e999}', '```json\n{"x":2}\n```'])
def test_strict_json_rejects_unreliable_forms(raw):
    with pytest.raises(ValueError):
        parse_json(raw)


def test_schema_and_accuracy_diverge_on_valid_but_inaccurate_result():
    sample = {"task": "extraction", "language": "zh", "answer": {"data": {"count": 2}}, "schema": {
        "type": "object", "properties": {"data": {"type": "object",
        "properties": {"count": {"type": "integer"}}, "required": ["count"]}}, "required": ["data"]}}
    result = metrics_for_response(sample, {"text": '{"data":{"count":3}}'}, None)
    assert result["json_valid"] == 1
    assert result["schema_compliant"] == 1
    assert result["extraction_exact"] == result["chinese_exact"] == result["field_accuracy"] == 0


def test_stream_reassembles_parallel_tool_arguments(monkeypatch):
    messages = [
        {"choices": [{"delta": {"role": "assistant"}}]},
        {"choices": [{"delta": {"tool_calls": [
            {"index": 0, "function": {"name": "city", "arguments": '{"name":"'}},
            {"index": 1, "function": {"name": "amount", "arguments": '{"n":'}}
        ]}}]},
        {"choices": [{"delta": {"tool_calls": [
            {"index": 1, "function": {"arguments": "3}"}},
            {"index": 0, "function": {"arguments": '成都"}'}}
        ]}, "finish_reason": "tool_calls"}]},
        {"choices": [], "timings": {"predicted_per_second": 12.3}, "usage": {"completion_tokens": 17}},
    ]
    response = io.BytesIO(b"".join(b"data: " + json.dumps(message).encode() + b"\n\n" for message in messages)
                          + b"data: [DONE]\n")
    monkeypatch.setattr("urllib.request.urlopen", lambda *args, **kwargs: response)
    actual = read_stream("http://127.0.0.1:8914", {}, 1)
    assert actual["calls"] == [{"name": "city", "arguments": '{"name":"成都"}'},
                               {"name": "amount", "arguments": '{"n":3}'}]
    assert actual["ttft_ms"] >= 0
    assert actual["finish"] == "tool_calls"
    assert actual["timings"]["predicted_per_second"] == 12.3
