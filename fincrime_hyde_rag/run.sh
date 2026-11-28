#!/usr/bin/env bash
# Local deployment: ./run.sh   ->  http://127.0.0.1:8000
set -euo pipefail
cd "$(dirname "$0")"
HOST="${HOST:-127.0.0.1}"
case "$HOST" in
  127.0.0.1|localhost|::1) ;;
  *) [ "${ALLOW_REMOTE:-}" = "1" ] || { echo "Refusing to bind to $HOST: the API has no authentication and spends your LLM key. Set ALLOW_REMOTE=1 (and ALLOWED_HOSTS) only behind your own access control." >&2; exit 1; } ;;
esac
# .venv/.ready marks a COMPLETE install, so an interrupted pip run is repaired on the next start
if [ ! -f .venv/.ready ]; then
  rm -rf .venv && python3 -m venv .venv && ./.venv/bin/pip install -q -r requirements.txt && touch .venv/.ready
fi
[ -f data/raw/transactions.csv ] || ./.venv/bin/python data/generate_synthetic.py
./.venv/bin/python -c "
import os, sys
sys.path.insert(0, '.')
from src.llm import load_dotenv; load_dotenv()
ok = bool(os.environ.get('OPENROUTER_API_KEY') or os.environ.get('ANTHROPIC_API_KEY') or os.environ.get('ANTHROPIC_AUTH_TOKEN'))
print('LLM credentials:', 'found' if ok else 'MISSING - add OPENROUTER_API_KEY to .env (answers will be extractive, HyDE skipped)')"
exec ./.venv/bin/uvicorn src.api:app --host "$HOST" --port "${PORT:-8000}"
