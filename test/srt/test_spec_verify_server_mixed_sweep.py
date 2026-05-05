"""Mixed-workload sweep: vary the split between two client types hitting the
SAME SGLang server, and measure TTFT / TPOT for each side independently.

The two client types:

  /generate    Normal LLM request — server runs full spec decoding
               (draft + verify) locally.
  /spec_verify Edge-style request — drafts come from a separate draft
               server, target server only verifies. Each edge holds KV
               between rounds via /spec_init and /spec_finish.

Both classes of requests share the same target GPU (req_to_token_pool,
KV allocator). Sweeping the split tells you how the two workloads
interfere — TTFT / TPOT of each side under varying mix.

Server requirements: launch with `--enable-spec-verify-server` AND a
speculative algorithm so both endpoints work. Mixed-mode is automatic.

Example:
    # Mixed target server on GPU 0:
    python -m sglang.launch_server \
        --model-path Qwen/Qwen3-8B \
        --enable-spec-verify-server \
        --speculative-algorithm DFLASH \
        --speculative-draft-model-path Qwen/Qwen3-1.7B \
        --speculative-num-draft-tokens 16 \
        --base-gpu-id 0 --port 30000

    # Draft server on GPU 1 (only edge clients use it):
    python -m sglang.launch_server \
        --model-path Qwen/Qwen3-1.7B \
        --skip-tokenizer-init \
        --base-gpu-id 1 --port 30001

    python test/srt/test_spec_verify_server_mixed_sweep.py \
        --splits 4,0 3,1 2,2 1,3 0,4 \
        --num-draft-tokens 16 --max-tokens 256

Each split is reported as `n_server,n_edge` — number of /generate clients
and /spec_verify edges concurrently active.
"""

import argparse
import os
import statistics
import sys
import threading
from typing import List, Optional, Tuple

# Reuse the per-client runners and ClientMetrics from the existing benchmark.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_spec_verify_server_benchmark import (  # noqa: E402
    ClientMetrics,
    build_fixed_length_prompt_ids,
    percentile,
    run_clients_parallel,
    run_edge_shared_simulation,
    run_server_client,
)
from transformers import AutoTokenizer  # noqa: E402


def parse_split(s: str) -> Tuple[int, int]:
    a, b = s.split(",")
    return int(a), int(b)


def summarize(metrics: List[ClientMetrics]) -> dict:
    succ = [m for m in metrics if m.error is None and m.ttft is not None]
    if not succ:
        return {
            "n_ok": 0,
            "n_total": len(metrics),
            "ttft_med": float("nan"),
            "ttft_p95": float("nan"),
            "tpot_med": float("nan"),
            "tpot_p95": float("nan"),
            "tput_agg": 0.0,
            "tput_per": 0.0,
            "total_tokens": 0,
        }
    ttfts = [m.ttft for m in succ]
    iters = [t for m in succ for t in m.inter_token_times]
    total_tokens = sum(m.total_tokens for m in succ)
    wall = max(m.end_time for m in succ) - min(m.start_time for m in succ)
    return {
        "n_ok": len(succ),
        "n_total": len(metrics),
        "ttft_med": statistics.median(ttfts),
        "ttft_p95": percentile(ttfts, 0.95),
        "tpot_med": statistics.median(iters) if iters else float("nan"),
        "tpot_p95": percentile(iters, 0.95) if iters else float("nan"),
        "tput_agg": total_tokens / wall if wall > 0 else 0.0,
        "tput_per": total_tokens / wall / len(succ) if wall > 0 else 0.0,
        "total_tokens": total_tokens,
    }


def fmt_ms(s: float) -> str:
    if s != s:  # NaN
        return "  -  "
    return f"{s*1000:5.1f}"


def fmt_row(split: Tuple[int, int], s: dict, e: dict) -> str:
    nsv, nedge = split
    return (
        f"{nsv:>2},{nedge:<2}  "
        f"|  {s['n_ok']:>2}/{s['n_total']:<2}  "
        f"{fmt_ms(s['ttft_med'])}/{fmt_ms(s['ttft_p95'])}  "
        f"{fmt_ms(s['tpot_med'])}/{fmt_ms(s['tpot_p95'])}  "
        f"{s['tput_agg']:>7.1f}  "
        f"|  {e['n_ok']:>2}/{e['n_total']:<2}  "
        f"{fmt_ms(e['ttft_med'])}/{fmt_ms(e['ttft_p95'])}  "
        f"{fmt_ms(e['tpot_med'])}/{fmt_ms(e['tpot_p95'])}  "
        f"{e['tput_agg']:>7.1f}  "
        f"|  {(s['tput_agg']+e['tput_agg']):>7.1f}"
    )


def run_split(
    args, prompt_ids, prompt_tok, K: int, n_server: int, n_edge: int
) -> Tuple[List[ClientMetrics], List[ClientMetrics]]:
    """Launch n_server normal /generate clients and n_edge edge clients in
    parallel against the SAME target server. Both finish independently;
    we wait for both before returning."""
    server_holder: List[List[ClientMetrics]] = [[]]
    edge_holder: List[List[ClientMetrics]] = [[]]

    def run_servers():
        if n_server > 0:

            def one(_i: int) -> ClientMetrics:
                return run_server_client(
                    args.server_url, prompt_ids, args.max_tokens
                )

            server_holder[0] = run_clients_parallel(n_server, one)

    def run_edges():
        if n_edge > 0:
            edge_holder[0] = run_edge_shared_simulation(
                args.server_url,
                args.draft_url,
                prompt_tok,
                prompt_ids,
                K,
                args.max_tokens,
                n_edge,
            )

    threads = [
        threading.Thread(target=run_servers, name="server-clients"),
        threading.Thread(target=run_edges, name="edge-clients"),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return server_holder[0], edge_holder[0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--server-url", default="http://127.0.0.1:30000")
    p.add_argument("--draft-url", default="http://127.0.0.1:30001")
    p.add_argument(
        "--draft-model",
        default="Qwen/Qwen3-1.7B",
        help="Used only for tokenizer (prompt construction). The actual draft model is on --draft-url.",
    )
    p.add_argument(
        "--num-draft-tokens",
        type=int,
        default=16,
        help="Must match the target server's --speculative-num-draft-tokens.",
    )
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--prompt-tokens", type=int, default=256)
    p.add_argument(
        "--tokenizer",
        default=None,
        help="Tokenizer name/path; defaults to --draft-model.",
    )
    p.add_argument(
        "--splits",
        nargs="+",
        type=parse_split,
        default=[(4, 0), (3, 1), (2, 2), (1, 3), (0, 4)],
        help=(
            "Splits to sweep, each as 'n_server,n_edge' "
            "(e.g. '--splits 4,0 2,2 0,4'). Default sweeps a fixed-total ramp."
        ),
    )
    p.add_argument(
        "--warmup",
        type=int,
        default=1,
        help="Warmup runs before the sweep (results discarded).",
    )
    args = p.parse_args()

    K = args.num_draft_tokens - 1

    tokenizer_path = args.tokenizer or args.draft_model
    print(f"[setup] tokenizer={tokenizer_path} prompt_tokens={args.prompt_tokens}")
    prompt_tok = AutoTokenizer.from_pretrained(tokenizer_path)
    prompt_ids = build_fixed_length_prompt_ids(prompt_tok, args.prompt_tokens)
    print(f"[setup] using {len(prompt_ids)} input tokens")
    print(f"[setup] target_server={args.server_url} draft_server={args.draft_url}")

    # Warmup using the first split (gets CUDA graphs / radix cache primed).
    if args.warmup > 0 and args.splits:
        ws, we = args.splits[0]
        # Warmup needs at least one client of each side that the run uses; if
        # the first split is one-sided, also warm the other side once.
        warm_pairs = [(ws, we)]
        if ws == 0:
            warm_pairs.append((1, we))
        if we == 0:
            warm_pairs.append((ws, 1))
        for w in range(args.warmup):
            for ns, ne in warm_pairs:
                print(f"[warmup {w+1}/{args.warmup}] n_server={ns} n_edge={ne}")
                run_split(args, prompt_ids, prompt_tok, K, ns, ne)

    # Sweep.
    print()
    print("=" * 130)
    print(
        "split   |  SERVER (/generate)                                  "
        "|  EDGE   (/spec_verify)                                |  agg"
    )
    print(
        "ns,ne   |  ok/N    TTFT m/p95 ms     TPOT m/p95 ms  tput/s     "
        "|  ok/N    TTFT m/p95 ms     TPOT m/p95 ms  tput/s     |  tput/s"
    )
    print("-" * 130)

    rows = []
    for split in args.splits:
        ns, ne = split
        print(f"[run] n_server={ns} n_edge={ne}")
        server_m, edge_m = run_split(args, prompt_ids, prompt_tok, K, ns, ne)
        s = summarize(server_m)
        e = summarize(edge_m)
        row = fmt_row(split, s, e)
        rows.append(row)
        print(row)

    # Reprint the rows together at the bottom for easy comparison.
    print()
    print("=" * 130)
    print(" SUMMARY")
    print("=" * 130)
    print(
        "split   |  SERVER (/generate)                                  "
        "|  EDGE   (/spec_verify)                                |  agg"
    )
    print(
        "ns,ne   |  ok/N    TTFT m/p95 ms     TPOT m/p95 ms  tput/s     "
        "|  ok/N    TTFT m/p95 ms     TPOT m/p95 ms  tput/s     |  tput/s"
    )
    print("-" * 130)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
