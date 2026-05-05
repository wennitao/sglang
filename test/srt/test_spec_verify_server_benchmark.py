"""Benchmark TTFT / TPOT / throughput for two configurations:

  --mode edge    Many edge devices generate drafts on a SEPARATE SGLang
                 draft server (own GPU, full optimized inference) and call
                 the spec-verify-only target server. Two SGLang servers
                 total — one verify, one draft.

  --mode server  Vanilla SGLang server runs everything (draft + verify) in
                 one process via spec decoding. Clients hit /generate.

Both modes use the same target model and same draft model and the same set
of concurrent clients, so the comparison is apples-to-apples on what
matters: TTFT, per-token latency, and aggregate throughput as observed by
the user.

Usage (start servers FIRST, then run this script).

    # ----- Edge mode -----
    # Verify-only target server on GPU 0:
    python -m sglang.launch_server \
        --model-path Qwen/Qwen3-8B \
        --enable-spec-verify-server \
        --speculative-algorithm DFLASH \
        --speculative-draft-model-path Qwen/Qwen3-1.7B \
        --speculative-num-draft-tokens 16 \
        --base-gpu-id 0 --port 30000

    # Draft server on GPU 1:
    python -m sglang.launch_server \
        --model-path Qwen/Qwen3-1.7B \
        --base-gpu-id 1 --port 30001

    python test/srt/test_spec_verify_server_benchmark.py --mode edge \
        --num-clients 4 --num-draft-tokens 16 \
        --server-url http://127.0.0.1:30000 \
        --draft-url  http://127.0.0.1:30001

    # ----- Server mode (vanilla SGLang spec decoding) -----
    python -m sglang.launch_server \
        --model-path Qwen/Qwen3-8B \
        --speculative-algorithm STANDALONE \
        --speculative-draft-model-path Qwen/Qwen3-1.7B \
        --speculative-num-draft-tokens 16 \
        --speculative-num-steps 15 \
        --speculative-eagle-topk 1 \
        --base-gpu-id 0 --port 30000

    python test/srt/test_spec_verify_server_benchmark.py --mode server \
        --num-clients 4
"""

import argparse
import json
import statistics
import threading
import time
from dataclasses import dataclass, field
from typing import List, Optional

import requests
from transformers import AutoTokenizer


# Long base text used to build a fixed-length prompt. We tokenize this and
# truncate to exactly --prompt-tokens, so all clients hit the same prefill
# cost regardless of model/tokenizer choice. A few paragraphs of factual prose
# (no system-prompt formatting) so the model produces meaningful continuation.
_BASE_TEXT = (
    "The history of artificial intelligence is a long and varied one, "
    "stretching back to early myths and stories about mechanical beings. "
    "However, the field of AI as we know it today began to take shape in "
    "the mid-twentieth century, with the invention of the digital computer "
    "and the formalization of mathematical logic. Researchers at the time "
    "were optimistic, believing that human-level intelligence in machines "
    "was just a few decades away. Many of the techniques developed during "
    "those early years, including symbolic reasoning, search algorithms, "
    "and knowledge representation, remain influential. The subsequent "
    "decades saw cycles of optimism and disillusionment, often referred to "
    "as AI summers and AI winters, as researchers grappled with the "
    "difficulty of capturing common sense and perception in code. The rise "
    "of statistical machine learning in the 1990s and 2000s shifted the "
    "field toward data-driven methods, and the deep learning revolution of "
    "the 2010s, powered by large datasets and accelerated hardware, "
    "produced systems that could match or exceed human performance on "
    "narrow tasks like image classification and speech recognition. More "
    "recently, large language models have demonstrated surprising "
    "capabilities across reasoning, coding, and creative writing tasks. "
    "These models are trained on enormous corpora of text and learn "
    "patterns that allow them to generate coherent and contextually "
    "appropriate responses to a wide variety of prompts. Nonetheless, "
    "questions about their reliability, safety, and societal impact remain "
    "active areas of research and debate. Continue the discussion below.\n\n"
)


def build_fixed_length_prompt_ids(tokenizer, n_tokens: int) -> list:
    """Tokenize the base text (repeated as needed) and return exactly n tokens."""
    text = _BASE_TEXT
    while True:
        ids = tokenizer.encode(text, add_special_tokens=True)
        if len(ids) >= n_tokens:
            return ids[:n_tokens]
        text = text + _BASE_TEXT


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


@dataclass
class ClientMetrics:
    ttft: Optional[float] = None  # seconds from request start to first token
    # Server-side time per call (verify call in edge mode, no analog in
    # streaming server mode where each token ticks from the model directly).
    server_step_times: List[float] = field(default_factory=list)
    server_step_tokens: List[int] = field(default_factory=list)
    # Edge-mode-only: local draft generation time per round (one entry per
    # /spec_verify call, shared across clients in the shared-draft sim since
    # one draft trajectory drives them all). Lets us split TPOT into draft
    # vs verify components and compare server-mode end-to-end.
    draft_step_times: List[float] = field(default_factory=list)
    # End-to-end inter-token time, averaged inside a step (call) by
    # dividing the step duration by tokens emitted in that step.
    inter_token_times: List[float] = field(default_factory=list)
    start_time: float = 0.0
    end_time: float = 0.0
    total_tokens: int = 0  # includes the first token
    error: Optional[str] = None


def percentile(xs: List[float], p: float) -> float:
    if not xs:
        return float("nan")
    s = sorted(xs)
    k = max(0, min(len(s) - 1, int(round(p * (len(s) - 1)))))
    return s[k]


def aggregate_and_print(metrics: List[ClientMetrics], label: str):
    succ = [m for m in metrics if m.error is None and m.ttft is not None]
    n_total = len(metrics)
    n_ok = len(succ)
    print()
    print("=" * 72)
    print(f" {label}   ({n_ok}/{n_total} clients succeeded)")
    print("=" * 72)
    if not succ:
        for m in metrics:
            if m.error:
                print(f"  error: {m.error}")
        return

    ttfts = [m.ttft for m in succ]
    iters = [t for m in succ for t in m.inter_token_times]
    server_times = [t for m in succ for t in m.server_step_times]
    server_tokens = [n for m in succ for n in m.server_step_tokens]
    draft_times = [t for m in succ for t in m.draft_step_times]

    total_tokens = sum(m.total_tokens for m in succ)
    wall = max(m.end_time for m in succ) - min(m.start_time for m in succ)

    def fmt_s(xs):
        if not xs:
            return "n/a"
        return (
            f"median={statistics.median(xs)*1000:7.1f}ms  "
            f"p95={percentile(xs, 0.95)*1000:7.1f}ms  "
            f"mean={statistics.mean(xs)*1000:7.1f}ms"
        )

    # Per-token versions of each step component.
    server_per_token = []
    if server_times and server_tokens:
        for st, n in zip(server_times, server_tokens):
            if n > 0:
                server_per_token.append(st / n)
    draft_per_token = []
    if draft_times and server_tokens:
        # In edge mode draft_times and server_tokens have one entry per
        # round per client; pair them up.
        for st, n in zip(draft_times, server_tokens):
            if n > 0:
                draft_per_token.append(st / n)

    print(f"TTFT             : {fmt_s(ttfts)}")
    print(f"TPOT (e2e)       : {fmt_s(iters)}")
    if server_per_token:
        print(f"TPOT (server)    : {fmt_s(server_per_token)}")
    if draft_per_token:
        print(f"TPOT (draft)     : {fmt_s(draft_per_token)}")
    if server_times:
        print(f"Step (server fwd): {fmt_s(server_times)}")
    if draft_times:
        # In shared-draft sim, this is the single local draft trajectory's
        # cost per round (replicated across clients in the list).
        print(f"Step (draft gen) : {fmt_s(draft_times)}")
    print(
        f"Throughput       : {total_tokens/wall:7.1f} tok/s aggregate, "
        f"{total_tokens/wall/n_ok:6.1f} tok/s per client"
    )
    print(f"Total tokens     : {total_tokens}  wall={wall:.2f}s")
    if server_tokens:
        avg_per_step = sum(server_tokens) / len(server_tokens)
        print(f"Avg tok/step     : {avg_per_step:.2f}")


# ---------------------------------------------------------------------------
# Edge mode (spec-verify-only server)
# ---------------------------------------------------------------------------


def _draft_generate_http(
    draft_url: str, batched_input_ids: List[List[int]], K: int
) -> List[List[int]]:
    """Ask a remote SGLang draft server for K greedy tokens per input.

    One batched HTTP call. Each input gets its own list of K output ids back.
    """
    payload = {
        "input_ids": batched_input_ids,
        "sampling_params": {
            "temperature": 0.0,
            "max_new_tokens": K,
            "ignore_eos": True,
        },
    }
    r = requests.post(f"{draft_url}/generate", json=payload, timeout=180)
    r.raise_for_status()
    out = r.json()
    if isinstance(out, dict):
        out = [out]
    drafts: List[List[int]] = []
    for entry in out:
        ids = list(entry.get("output_ids") or [])
        if len(ids) < K:
            # Pad to K with zeros if the server returned fewer (shouldn't
            # happen with ignore_eos=True). Better to log and continue than
            # crash the whole round.
            ids = ids + [0] * (K - len(ids))
        drafts.append(ids[:K])
    return drafts


def run_edge_shared_simulation(
    server_url: str,
    draft_url: str,
    tokenizer,
    prompt_ids: list,
    K: int,
    max_tokens: int,
    num_clients: int,
) -> List[ClientMetrics]:
    """N independent edge trajectories driven by a separate draft server.

    Each edge has its own `committed` token history. Per round we send one
    batched /generate call to a separate SGLang draft server (running on its
    own GPU), then fire N /spec_verify calls to the verify server in
    parallel.

    Why a separate server (not in-process sgl.Engine): the Engine API has
    per-call dispatch overhead (TokenizerManager + asyncio + scheduler tick)
    that doesn't exist when the draft is part of the server-mode tight loop.
    Running the draft as a full SGLang server amortizes dispatch over a
    persistent scheduler tick, mimicking what real edge devices would do
    with a local optimized runtime.
    """
    metrics = [ClientMetrics() for _ in range(num_clients)]
    rids: List[Optional[str]] = [None] * num_clients

    start = time.time()
    for m in metrics:
        m.start_time = start

    # ---- Phase 1: parallel /spec_init for all N edges ----
    init_results: List[Optional[tuple]] = [None] * num_clients

    def do_init(i: int):
        t0 = time.time()
        try:
            r = requests.post(
                f"{server_url}/spec_init",
                json={
                    "input_ids": prompt_ids,
                    "sampling_params": {"temperature": 0.0},
                },
                timeout=180,
            ).json()
            init_results[i] = (time.time() - t0, r)
        except Exception as e:
            init_results[i] = (
                time.time() - t0,
                {"success": False, "error": repr(e)},
            )

    threads = [
        threading.Thread(target=do_init, args=(i,))
        for i in range(num_clients)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    first_token: Optional[int] = None
    for i, (dur, r) in enumerate(init_results):
        if r.get("success"):
            metrics[i].ttft = dur
            metrics[i].total_tokens = 1
            rids[i] = r["rid"]
            if first_token is None:
                first_token = r["first_token_id"]
        else:
            metrics[i].error = f"spec_init: {r.get('error')}"

    if first_token is None:
        for m in metrics:
            m.end_time = time.time()
        return metrics

    # ---- Phase 2: per-edge trajectory state ----
    # Each edge has its own committed token list (everything generated so
    # far, excluding the prompt). After /spec_init, each edge's committed
    # list starts with its own first_token (these will be identical across
    # edges with greedy + same prompt + deterministic prefill, but tracking
    # per-edge keeps us correct if they ever diverge).
    committed_per_edge: List[List[int]] = [None] * num_clients  # type: ignore
    eos_per_edge: List[bool] = [False] * num_clients
    for i, (_dur, r) in enumerate(init_results):
        if r.get("success"):
            committed_per_edge[i] = [r["first_token_id"]]

    last_token_time = time.time()
    eos_token_id = tokenizer.eos_token_id

    def is_active(i: int) -> bool:
        return (
            metrics[i].error is None
            and not eos_per_edge[i]
            and metrics[i].total_tokens < max_tokens
            and committed_per_edge[i] is not None
        )

    # ---- Phase 3: round loop ----
    while any(is_active(i) for i in range(num_clients)):
        active_idx = [i for i in range(num_clients) if is_active(i)]

        # 3a. Batched draft generation: one /generate call to the remote
        # draft server. Each input is (prompt + committed[i]); the draft
        # server's radix cache shares prefix overlap across edges and rounds.
        batched_inputs = [
            list(prompt_ids) + committed_per_edge[i] for i in active_idx
        ]
        t_draft = time.time()
        per_edge_drafts = _draft_generate_http(draft_url, batched_inputs, K)
        draft_dur = time.time() - t_draft

        # 3b. Fire one /spec_verify per active edge in parallel.
        verify_results: List[Optional[tuple]] = [None] * num_clients

        def do_verify(idx: int, drafts_for_edge: List[int]):
            t0 = time.time()
            try:
                r = requests.post(
                    f"{server_url}/spec_verify",
                    json={
                        "rid": rids[idx],
                        "draft_token_ids": drafts_for_edge,
                    },
                    timeout=120,
                ).json()
                verify_results[idx] = (time.time() - t0, r)
            except Exception as e:
                verify_results[idx] = (None, {"success": False, "error": repr(e)})

        vthreads = [
            threading.Thread(target=do_verify, args=(i, per_edge_drafts[j]))
            for j, i in enumerate(active_idx)
        ]
        for t in vthreads:
            t.start()
        for t in vthreads:
            t.join()

        # 3c. Apply each edge's response to its OWN committed list.
        now = time.time()
        for j, i in enumerate(active_idx):
            vr = verify_results[i]
            if vr is None:
                continue
            dur, r = vr
            if r.get("success"):
                accepted = r["accepted_token_ids"]
                new_bonus = r["next_token_id"]
                n_new = len(accepted) + 1
                metrics[i].server_step_times.append(dur)
                metrics[i].server_step_tokens.append(n_new)
                metrics[i].draft_step_times.append(draft_dur)
                metrics[i].inter_token_times.append(
                    (now - last_token_time) / n_new
                )
                metrics[i].total_tokens += n_new
                committed_per_edge[i].extend(accepted)
                committed_per_edge[i].append(new_bonus)
                if eos_token_id is not None and new_bonus == eos_token_id:
                    eos_per_edge[i] = True
            else:
                metrics[i].error = f"spec_verify: {r.get('error')}"
        last_token_time = now

    # ---- Cleanup: parallel /spec_finish ----
    def do_finish(i: int):
        if rids[i] is None:
            return
        try:
            requests.post(
                f"{server_url}/spec_finish",
                json={"rid": rids[i]},
                timeout=10,
            )
        except Exception:
            pass

    fthreads = [
        threading.Thread(target=do_finish, args=(i,))
        for i in range(num_clients)
    ]
    for t in fthreads:
        t.start()
    for t in fthreads:
        t.join()

    end = time.time()
    for m in metrics:
        m.end_time = end
    return metrics


# ---------------------------------------------------------------------------
# Server mode (vanilla SGLang spec decoding via /generate streaming)
# ---------------------------------------------------------------------------


def run_server_client(
    server_url: str, prompt_ids: list, max_tokens: int
) -> ClientMetrics:
    m = ClientMetrics()
    m.start_time = time.time()
    try:
        payload = {
            "input_ids": prompt_ids,
            "sampling_params": {
                "temperature": 0.0,
                "max_new_tokens": max_tokens,
            },
            "stream": True,
        }
        prev_count = 0
        last_token_time = None
        with requests.post(
            f"{server_url}/generate",
            json=payload,
            stream=True,
            timeout=180,
        ) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line:
                    continue
                if not line.startswith(b"data: "):
                    continue
                data = line[6:].decode()
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except json.JSONDecodeError:
                    continue
                meta = chunk.get("meta_info") or {}
                completion = meta.get("completion_tokens", 0)
                if completion > prev_count:
                    n_new = completion - prev_count
                    now = time.time()
                    if m.ttft is None:
                        m.ttft = now - m.start_time
                    else:
                        m.inter_token_times.append(
                            (now - last_token_time) / n_new
                        )
                    last_token_time = now
                    prev_count = completion
        m.total_tokens = prev_count
        if m.ttft is None and prev_count == 0:
            m.error = "no tokens streamed"
    except Exception as e:
        m.error = f"exception: {e!r}"
    finally:
        m.end_time = time.time()
    return m


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def run_clients_parallel(num_clients: int, run_one) -> List[ClientMetrics]:
    results: List[Optional[ClientMetrics]] = [None] * num_clients
    threads: List[threading.Thread] = []

    def worker(i: int):
        results[i] = run_one(i)

    for i in range(num_clients):
        t = threading.Thread(target=worker, args=(i,))
        threads.append(t)
    # Start all threads near-simultaneously so the server actually sees
    # concurrent load. Brief stagger reduces the chance of rate-limit
    # interactions but keeps batching opportunities intact.
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return [r for r in results if r is not None]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["edge", "server"], required=True)
    p.add_argument("--server-url", default="http://127.0.0.1:30000")
    p.add_argument("--draft-model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--num-clients", type=int, default=4)
    p.add_argument(
        "--num-draft-tokens",
        type=int,
        default=16,
        help="Edge mode only. Must match server's --speculative-num-draft-tokens.",
    )
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument(
        "--draft-url",
        default="http://127.0.0.1:30001",
        help=(
            "URL of a separate SGLang server running the draft model "
            "(edge mode). Launch it with --base-gpu-id pointing at a free "
            "GPU. See the docstring at the top of this script."
        ),
    )
    p.add_argument(
        "--prompt-tokens",
        type=int,
        default=256,
        help="Fixed prompt length in tokens. Same for every client and both modes.",
    )
    p.add_argument(
        "--tokenizer",
        default=None,
        help=(
            "Tokenizer name/path to build the fixed-length prompt. "
            "Defaults to --draft-model. Should match the server's target model "
            "tokenizer for fair comparison (Qwen3-1.7B and Qwen3-8B share a "
            "tokenizer)."
        ),
    )
    p.add_argument(
        "--warmup",
        type=int,
        default=1,
        help="Number of full warmup runs (results discarded).",
    )
    args = p.parse_args()

    K = args.num_draft_tokens - 1

    # Build the shared fixed-length prompt once.
    tokenizer_path = args.tokenizer or args.draft_model
    print(f"[prompt] tokenizing with {tokenizer_path}")
    prompt_tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    prompt_ids = build_fixed_length_prompt_ids(prompt_tokenizer, args.prompt_tokens)
    print(f"[prompt] using {len(prompt_ids)} input tokens (target {args.prompt_tokens})")

    if args.mode == "edge":
        print(
            f"[edge] using draft server at {args.draft_url} "
            f"(launch a separate sglang server there with the draft model)"
        )
        tokenizer = (
            prompt_tokenizer
            if tokenizer_path == args.draft_model
            else AutoTokenizer.from_pretrained(args.draft_model)
        )

        def run_all() -> List[ClientMetrics]:
            return run_edge_shared_simulation(
                args.server_url,
                args.draft_url,
                tokenizer,
                prompt_ids,
                K,
                args.max_tokens,
                args.num_clients,
            )
    else:

        def run_one(i: int) -> ClientMetrics:
            return run_server_client(
                args.server_url, prompt_ids, args.max_tokens
            )

        def run_all() -> List[ClientMetrics]:
            return run_clients_parallel(args.num_clients, run_one)

    for w in range(args.warmup):
        print(f"[warmup {w+1}/{args.warmup}]")
        run_all()

    print(
        f"[run] mode={args.mode} clients={args.num_clients} "
        f"max_tokens={args.max_tokens}"
    )
    metrics = run_all()
    aggregate_and_print(metrics, args.mode.upper())


if __name__ == "__main__":
    main()
