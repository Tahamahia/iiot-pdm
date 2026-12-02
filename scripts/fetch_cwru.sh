#!/usr/bin/env bash
exec python "$(dirname "$0")/fetch_cwru.py" "$@"  # wrapper kept for old instructions; see fetch_cwru.py
