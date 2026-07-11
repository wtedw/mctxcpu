set shell := ["bash", "-eu", "-o", "pipefail", "-c"]

bench := "uv run python -u scripts/bench_vs_mctx.py"
chess_cython_args := "--env chess --batch 256 --conv-model bn --conv-width 384 --conv-depth 32 --opt --opt-k 64 --no-opt-backward --repeats 1 --cython-only"

default:
    @just --list

# Run the full chess Cython-only benchmark sweep from the TPU test notes.
test: bench-chess-cython

# Run both pasted benchmark ranges.
bench-chess-cython:
    just bench-chess-cython-sims "64 128 256 512 1024 2048 4096"
    just bench-chess-cython-sims "8192 16384"

# Run the chess Cython-only benchmark with a custom sims list.
bench-chess-cython-sims sims:
    {{bench}} {{chess_cython_args}} --sims {{sims}}
