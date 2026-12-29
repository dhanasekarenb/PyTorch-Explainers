#!/bin/bash
# Runs a heavy command when one of two shared places is free, so many runs do not fill the memory together.
# Usage: bash tools/explainers/queue.sh <command> [args]
dir="${XDG_RUNTIME_DIR:-/tmp}/explainers-queue"
mkdir -p "$dir"
while :; do
  for place in 1 2; do
    exec 9>"$dir/$place"
    if flock -n 9; then
      "$@" 9>&-
      exit $?
    fi
  done
  sleep 2
done
