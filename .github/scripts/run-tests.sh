#!/usr/bin/env bash
# Runs the test suite, or the tests Auryn selected for a pull request, from
# graphrag_sdk/. Arguments are passed on to pytest.
#
# RUN_ALL=false: run the selection that select-tests uploaded (Auryn's pytest
# plugin, auryn_select.py, and its lists of ids), downloaded to
# $RUNNER_TEMP/auryn-selection. The plugin collects only the selected test
# files and keeps only the selected tests: a parametrized test's selected
# cases, and the cases the recording never measured.
# Anything else, or a selection that is missing: the whole suite.
set -euo pipefail

dir="${RUNNER_TEMP:-/tmp}/auryn-selection"

if [ "${RUN_ALL:-true}" != false ]; then
  exec python -m pytest tests/ "$@"
fi
if [ ! -f "$dir/auryn_select.py" ] || [ ! -f "$dir/auryn_tests.txt" ]; then
  echo "::warning::Auryn's selection is missing: running the whole suite."
  exec python -m pytest tests/ "$@"
fi

n=$(grep -c . "$dir/auryn_tests.txt" || true)
if [ "$n" -eq 0 ]; then
  echo "No tests selected: no test runs the code this pull request changes."
  exit 0
fi
echo "Running the $n tests Auryn selected."
PYTHONPATH="$dir${PYTHONPATH:+:$PYTHONPATH}" exec python -m pytest -p auryn_select tests/ "$@"
