#!/bin/sh
# Stage 2 only: run the pinned harness image entrypoint, then publish /candidate for the host runner.
export PYTHONPATH=/app/runtime${PYTHONPATH:+:$PYTHONPATH}
python3 /app/runtime/mimo_harness.py "$@"
rc=$?
chmod -R a+rX /candidate 2>/dev/null || true
exit "$rc"