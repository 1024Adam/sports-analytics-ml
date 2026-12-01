"""Verify the synthetic Gemini workflow's bounded model fallback offline."""

from __future__ import annotations

import os
import shutil
import subprocess
import textwrap
from pathlib import Path

import pytest

WORKFLOW = (
    Path(__file__).resolve().parents[2] / ".github" / "workflows" / "gemini-suggestion-proof.yml"
)


def _request_function() -> str:
    workflow = WORKFLOW.read_text(encoding="utf-8")
    start = workflow.index("          request_with_backoff() {\n")
    end = workflow.index("\n          }\n\n          request_with_backoff", start)
    return textwrap.dedent(workflow[start : end + len("\n          }")])


@pytest.mark.parametrize(
    ("statuses", "expected_status", "expected_calls", "delay_ranges"),
    [
        ("200", "200", ["200 gemini-4-hydrogen"], []),
        (
            "503,200",
            "200",
            ["503 gemini-4-hydrogen", "200 gemini-3.8-flash"],
            [(12, 15)],
        ),
        (
            "503,503,200",
            "200",
            [
                "503 gemini-4-hydrogen",
                "503 gemini-3.8-flash",
                "200 gemini-3.5-flash-lite",
            ],
            [(12, 15), (24, 30)],
        ),
        (
            "503,503,503,200",
            "503",
            [
                "503 gemini-4-hydrogen",
                "503 gemini-3.8-flash",
                "503 gemini-3.5-flash-lite",
            ],
            [(12, 15), (24, 30)],
        ),
        ("429", "429", ["429 gemini-4-hydrogen"], []),
        (
            "503,429",
            "429",
            ["503 gemini-4-hydrogen", "429 gemini-3.8-flash"],
            [(12, 15)],
        ),
        ("401", "401", ["401 gemini-4-hydrogen"], []),
        ("403", "403", ["403 gemini-4-hydrogen"], []),
        ("500", "500", ["500 gemini-4-hydrogen"], []),
    ],
)
def test_503_fallback_is_bounded_and_other_statuses_stop(
    tmp_path: Path,
    statuses: str,
    expected_status: str,
    expected_calls: list[str],
    delay_ranges: list[tuple[int, int]],
) -> None:
    result, calls, delays = _run_request(tmp_path, statuses)
    assert result.returncode == 0, result.stderr
    assert f"FINAL_STATUS={expected_status}" in result.stdout
    assert calls == expected_calls
    assert len(delays) == len(delay_ranges)
    for delay, (minimum, maximum) in zip(delays, delay_ranges, strict=True):
        assert minimum <= int(delay) <= maximum


@pytest.mark.parametrize(
    ("statuses", "expected_calls", "expected_sleeps"),
    [("network,200", 1, 0), ("503,network,200", 2, 1), ("503,503,network,200", 3, 2)],
)
def test_transport_errors_stop_without_retry(
    tmp_path: Path, statuses: str, expected_calls: int, expected_sleeps: int
) -> None:
    result, calls, delays = _run_request(tmp_path, statuses)
    assert result.returncode == 7
    assert "curl exit code 7; not retrying" in result.stdout
    assert len(calls) == expected_calls
    assert len(delays) == expected_sleeps


@pytest.mark.skipif(shutil.which("jq") is None, reason="workflow requires jq")
@pytest.mark.parametrize(
    ("statuses", "body", "succeeds", "expected_calls"),
    [
        (
            "200",
            '{"candidates":[{"finishReason":"STOP","content":{"parts":'
            '[{"text":"Synthetic factory proof: proposals are reviewed."}]}}]}',
            True,
            1,
        ),
        (
            "503,200",
            '{"candidates":[{"finishReason":"STOP","content":{"parts":'
            '[{"text":"Synthetic factory proof: proposals are reviewed."}]}}]}',
            True,
            2,
        ),
        (
            "503,503,200",
            '{"candidates":[{"finishReason":"STOP","content":{"parts":'
            '[{"text":"Synthetic factory proof: proposals are reviewed."}]}}]}',
            True,
            3,
        ),
        ("200,200", '{"candidates":[]}', False, 1),
        ("200,200", "not json", False, 1),
        ("503,200,200", '{"candidates":[]}', False, 2),
        ("503,503,200,200", '{"candidates":[]}', False, 3),
        ("503,503,503,200", '{"error":{"status":"UNAVAILABLE"}}', False, 3),
        ("429", '{"error":{"status":"RESOURCE_EXHAUSTED"}}', False, 1),
        ("503,429,200", '{"error":{"status":"UNAVAILABLE"}}', False, 2),
        ("503,200", '{"error":{"status":"RESOURCE_EXHAUSTED"}}', False, 1),
        ("503,200", '{"error":{"status":"UNAUTHENTICATED"}}', False, 1),
        ("503,200", '{"error":{"status":"PERMISSION_DENIED"}}', False, 1),
        ("network,200", "", False, 1),
    ],
)
def test_full_proposal_step_fails_closed(
    tmp_path: Path, statuses: str, body: str, succeeds: bool, expected_calls: int
) -> None:
    result, calls, _ = _run_request(tmp_path, statuses, body=body)
    output = (tmp_path / "output").read_text(encoding="utf-8")
    assert (result.returncode == 0) is succeeds
    assert len(calls) == expected_calls
    expected_models = ["gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.5-flash-lite"]
    assert [call.split()[1] for call in calls] == expected_models[:expected_calls]
    if succeeds:
        assert output == "suggestion=Synthetic factory proof: proposals are reviewed.\n"
    else:
        assert output == ""


def test_missing_api_key_stops_before_request(tmp_path: Path) -> None:
    result, calls, delays = _run_request(tmp_path, "200", body="{}", api_key="")
    assert result.returncode != 0
    assert "::error::GEMINI_API_KEY is missing" in result.stdout
    assert calls == []
    assert delays == []
    assert (tmp_path / "output").read_text(encoding="utf-8") == ""


def _run_request(
    tmp_path: Path, statuses: str, *, body: str | None = None, api_key: str = "synthetic-test-key"
) -> tuple[subprocess.CompletedProcess[str], list[str], list[str]]:
    call_log = tmp_path / "calls"
    sleep_log = tmp_path / "sleeps"
    call_log.touch()
    sleep_log.touch()
    output = tmp_path / "output"
    output.touch()
    body_file = tmp_path / "body"
    body_file.write_text(body or "", encoding="utf-8")
    mock_commands = textwrap.dedent(
        """\
            curl() {
              local count code output_path url
              local -a codes
              count=$(wc -l < "$CALL_LOG")
              IFS=, read -r -a codes <<< "$MOCK_STATUSES"
              code="${codes[$count]}"
              while [ "$#" -gt 0 ]; do
                if [ "$1" = --output ]; then
                  output_path="$2"
                  shift 2
                else
                  if [[ "$1" == https://generativelanguage.googleapis.com/* ]]; then
                    url="$1"
                  fi
                  shift
                fi
              done
              url="${url##*/}"
              printf '%s %s\\n' "$code" "${url%:generateContent}" >> "$CALL_LOG"
              if [ "$code" = network ]; then
                return 7
              fi
              cp "$MOCK_BODY" "$output_path"
              printf '%s' "$code"
            }
            sleep() { printf '%s\\n' "$1" >> "$SLEEP_LOG"; }
            """
    )
    if body is None:
        script = (
            "set -euo pipefail\nresponse=/dev/null\n"
            + mock_commands
            + _request_function()
            + '\nrequest_with_backoff\nprintf "FINAL_STATUS=%s\\n" "$status"\n'
        )
    else:
        workflow = WORKFLOW.read_text(encoding="utf-8")
        start = workflow.index("        run: |\n") + len("        run: |\n")
        end = workflow.index("\n  apply:\n", start)
        script = mock_commands + textwrap.dedent(workflow[start:end])
    env = {
        **os.environ,
        "CALL_LOG": str(call_log),
        "SLEEP_LOG": str(sleep_log),
        "MOCK_STATUSES": statuses,
        "MOCK_BODY": str(body_file),
        "GITHUB_OUTPUT": str(output),
        "GEMINI_API_KEY": api_key,
    }
    result = subprocess.run(
        ["bash", "-c", script],
        capture_output=True,
        text=True,
        env=env,
        check=False,
        timeout=10,
    )
    return (
        result,
        call_log.read_text(encoding="utf-8").splitlines(),
        sleep_log.read_text(encoding="utf-8").splitlines(),
    )
