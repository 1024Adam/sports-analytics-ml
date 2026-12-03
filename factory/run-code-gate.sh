#!/usr/bin/env bash
set -euo pipefail

workspace="${GITHUB_WORKSPACE:-$PWD}"
venv="${RUNNER_TEMP:?RUNNER_TEMP must name a private runner directory}/factory-code-venv"
image="factory-code-gate:local"
fixture="${FACTORY_GATE_FIXTURE:-issue-75}"

case "$fixture" in
  issue-66|issue-71|issue-75) ;;
  *) echo "Unsupported factory gate fixture" >&2; exit 1 ;;
esac

run_gate() {
    docker run --rm --network none --read-only --cap-drop ALL \
      --security-opt no-new-privileges --pids-limit 512 \
      --tmpfs /tmp:rw,nosuid,nodev,size=2g \
      --user "$(id -u):$(id -g)" \
      --mount "type=bind,src=$workspace,dst=/workspace,readonly" \
      --mount "type=bind,src=$venv,dst=/opt/factory-venv,readonly" \
      --workdir /workspace \
      --env HOME=/tmp \
      --env UV_CACHE_DIR=/tmp/uv-cache \
      --env UV_PROJECT_ENVIRONMENT=/opt/factory-venv \
      --env UV_NO_SYNC=1 \
      --env UV_OFFLINE=1 \
      --env PYTHONDONTWRITEBYTECODE=1 \
      --env PYTEST_ADDOPTS="-p no:cacheprovider" \
      --env COVERAGE_FILE=/tmp/coverage \
      --env MYPY_CACHE_DIR=/tmp/mypy \
      --env RUFF_CACHE_DIR=/tmp/ruff \
      --env POLARS_MAX_THREADS=4 \
      --env POLARS_ASYNC_THREAD_COUNT=2 \
      --env POLARS_MAX_BLOCKING_THREAD_COUNT=8 \
      --env OPENBLAS_NUM_THREADS=1 \
      --env OMP_NUM_THREADS=1 \
      --env "FACTORY_GATE_FIXTURE=$fixture" \
      "$image" sh -eu -c '
        test ! -S /var/run/docker.sock
        test ! -w /workspace
        python -c "import socket; s = socket.socket(); s.settimeout(1); assert s.connect_ex((\"1.1.1.1\", 443)) != 0"
        case "$FACTORY_GATE_FIXTURE" in
          issue-66) acceptance=factory/fixtures/check_odds_conversion.py ;;
          issue-71|issue-75) acceptance=factory/fixtures/check_fractional_odds.py ;;
          *) exit 127 ;;
        esac
        case "$1" in
          all)
            uv run ruff check .
            uv run ruff format --check .
            uv run mypy src tests
            uv run python "$acceptance"
            uv run pytest --cov=sports_ml --cov-fail-under=90
            uv run mypy factory/tests
            uv run pytest factory/tests
            ;;
          preflight) uv sync --check --locked --offline ;;
          lint) uv run ruff check . ;;
          lint-feedback) uv run python -m factory.code_feedback ;;
          format) uv run ruff format --check . ;;
          types) uv run mypy src tests ;;
          types-feedback) uv run python -m factory.code_feedback types ;;
          acceptance) uv run python "$acceptance" ;;
          tests) uv run pytest --cov=sports_ml --cov-fail-under=90 ;;
          factory-types) uv run mypy factory/tests ;;
          factory-tests) uv run pytest factory/tests ;;
          *) exit 127 ;;
        esac
      ' sh "$1"
}

case "${1:-}" in
  prepare)
    mkdir -p "$venv"
    docker build -t "$image" -f "$workspace/factory/Dockerfile.code-gate" "$workspace/factory"
    docker run --rm --user "$(id -u):$(id -g)" \
      --mount "type=bind,src=$workspace,dst=/workspace,readonly" \
      --mount "type=bind,src=$venv,dst=/opt/factory-venv" \
      --workdir /workspace \
      --env HOME=/tmp \
      --env UV_CACHE_DIR=/tmp/uv-cache \
      --env UV_PROJECT_ENVIRONMENT=/opt/factory-venv \
      "$image" uv sync --locked --dev
    ;;
  run)
    run_gate all
    ;;
  format)
    formatted="${RUNNER_TEMP}/factory-formatted"
    mkdir -p "$formatted/src/sports_ml/core/market" "$formatted/tests/core/market"
    cp "$workspace/src/sports_ml/core/market/fractional_odds.py" "$formatted/src/sports_ml/core/market/fractional_odds.py"
    cp "$workspace/tests/core/market/test_fractional_odds.py" "$formatted/tests/core/market/test_fractional_odds.py"
    docker run --rm --network none --read-only --cap-drop ALL \
      --security-opt no-new-privileges --pids-limit 512 \
      --tmpfs /tmp:rw,nosuid,nodev,size=2g --user "$(id -u):$(id -g)" \
      --mount "type=bind,src=$workspace,dst=/workspace,readonly" \
      --mount "type=bind,src=$venv,dst=/opt/factory-venv,readonly" \
      --mount "type=bind,src=$formatted,dst=/output" \
      --workdir /workspace --env HOME=/tmp --env UV_CACHE_DIR=/tmp/uv-cache \
      --env UV_PROJECT_ENVIRONMENT=/opt/factory-venv --env UV_NO_SYNC=1 --env UV_OFFLINE=1 \
      --env PYTHONDONTWRITEBYTECODE=1 --env RUFF_CACHE_DIR=/tmp/ruff \
      "$image" uv run python -m factory.code_feedback format
    ;;
  diagnose)
    if [ "$fixture" != issue-71 ] && [ "$fixture" != issue-75 ]; then
      echo "Diagnostics require a fractional-odds fixture" >&2
      exit 1
    fi
    if ! run_gate preflight >/dev/null 2>&1; then
      echo "Isolated gate preflight failed" >&2
      exit 1
    fi
    for category in lint format types acceptance tests factory-types factory-tests; do
      if run_gate "$category" >/dev/null 2>&1; then
        continue
      else
        status=$?
      fi
      # pytest also reports collection failures with exit code 2.
      if { [ "$status" -ne 1 ] && ! { [ "$category" = tests ] && [ "$status" -eq 2 ]; }; } ||
         [ "$category" = factory-types ] || [ "$category" = factory-tests ]; then
        echo "Isolated gate failed unexpectedly at $category (exit $status)" >&2
        exit 1
      fi
      feedback="$category"
      if [ "$category" = lint ]; then
        feedback="$(run_gate lint-feedback)"
      elif [ "$category" = types ]; then
        feedback="$(run_gate types-feedback)"
      fi
      printf 'result=failed\nfeedback=%s\n' "$feedback" >> "${GITHUB_OUTPUT:?}"
      echo "Isolated validation failed: $category"
      exit 0
    done
    printf 'result=passed\nfeedback=\n' >> "${GITHUB_OUTPUT:?}"
    ;;
  *)
    echo "Usage: bash factory/run-code-gate.sh prepare|run|format|diagnose" >&2
    exit 2
    ;;
esac
