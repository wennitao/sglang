"""Benchmark TTFT / TPOT / throughput for two configurations:

  --mode edge    Many edge devices generate drafts locally and call the
                 spec-verify-only server (this codebase's new feature).
                 Server runs only target-model prefill + verify.

  --mode server  Vanilla SGLang server runs everything (draft + verify).
                 Clients hit /generate with streaming; spec decoding happens
                 entirely server-side.

Both modes use the same target model and same draft model and the same set of
concurrent clients, so the comparison is apples-to-apples on what matters:
TTFT, per-token latency, and aggregate throughput as observed by the user.

Caveat: in edge mode this script runs ALL clients' draft models on a single
local GPU (with a lock), serializing draft work. That artificially inflates
client-side latency at high --num-clients. For a fair comparison against
server mode, look at the per-step server time we also report (`server-only
TPOT`), which excludes local draft overhead.

Usage (run server in the right mode FIRST, then run this script).

    # Edge mode — server launched as spec-verify-only:
    python -m sglang.launch_server \
        --model-path Qwen/Qwen3-8B \
        --enable-spec-verify-server \
        --speculative-algorithm DFLASH \
        --speculative-draft-model-path Qwen/Qwen3-1.7B \
        --speculative-num-draft-tokens 16 \
        --port 30000

    python test/srt/test_spec_verify_server_benchmark.py --mode edge \
        --num-clients 4 --num-draft-tokens 16

    # Server mode — vanilla SGLang with spec decoding:
    python -m sglang.launch_server \
        --model-path Qwen/Qwen3-8B \
        --speculative-algorithm DFLASH \
        --speculative-draft-model-path Qwen/Qwen3-1.7B \
        --speculative-num-draft-tokens 16 \
        --port 30000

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
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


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

    server_per_token = []
    if server_times and server_tokens:
        for st, n in zip(server_times, server_tokens):
            if n > 0:
                server_per_token.append(st / n)

    print(f"TTFT          : {fmt_s(ttfts)}")
    print(f"TPOT (e2e)    : {fmt_s(iters)}")
    if server_per_token:
        print(f"TPOT (server) : {fmt_s(server_per_token)}")
    print(
        f"Throughput    : {total_tokens/wall:7.1f} tok/s aggregate, "
        f"{total_tokens/wall/n_ok:6.1f} tok/s per client"
    )
    print(f"Total tokens  : {total_tokens}  wall={wall:.2f}s")
    if server_tokens:
        avg_per_step = sum(server_tokens) / len(server_tokens)
        print(f"Avg tok/step  : {avg_per_step:.2f}")


# ---------------------------------------------------------------------------
# Edge mode (spec-verify-only server)
# ---------------------------------------------------------------------------


def crop_kv(past_kv, target_len: int):
    if hasattr(past_kv, "crop"):
        past_kv.crop(target_len)
        return past_kv
    return tuple(
        (
            k[..., :target_len, :].contiguous(),
            v[..., :target_len, :].contiguous(),
        )
        for k, v in past_kv
    )


def run_edge_shared_simulation(
    server_url: str,
    model,
    tokenizer,
    device: str,
    prompt_ids: list,
    K: int,
    max_tokens: int,
    num_clients: int,
) -> List[ClientMetrics]:
    """Shared-draft simulation of N edges hitting the same server.

    Real edges would each have their own GPU drafting independently; we
    approximate that by running ONE draft trajectory locally and replicating
    its drafts to N concurrent /spec_verify requests against N distinct rids
    on the server. This isolates the server's batching/throughput from any
    local-GPU contention. Per-round flow:

      1. Generate K drafts once with the local draft model.
      2. Fire N /spec_verify requests in parallel, one per rid.
      3. Wait for all N responses; advance the local draft trajectory based
         on edge 0's response (with greedy + identical inputs all responses
         should match).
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

    # ---- Phase 2: local draft prefill (once, shared by all virtual edges) ----
    with torch.inference_mode():
        out = model(torch.tensor([prompt_ids], device=device), use_cache=True)
        past = out.past_key_values
    draft_committed = len(prompt_ids)
    bonus = first_token
    last_token_time = time.time()

    # ---- Phase 3: round loop ----
    def alive_count() -> int:
        return sum(1 for m in metrics if m.error is None)

    def min_tokens() -> int:
        ts = [m.total_tokens for m in metrics if m.error is None]
        return min(ts) if ts else max_tokens

    while min_tokens() < max_tokens and alive_count() > 0:
        d_start = draft_committed

        # 3a. Local draft generation (one trajectory).
        with torch.inference_mode():
            out = model(
                torch.tensor([[bonus]], device=device),
                past_key_values=past,
                use_cache=True,
            )
            past = out.past_key_values
            last_logits = out.logits[:, -1, :]
            draft_committed = d_start + 1

            drafts: List[int] = []
            for k in range(K):
                tok = int(torch.argmax(last_logits).item())
                drafts.append(tok)
                if k < K - 1:
                    out = model(
                        torch.tensor([[tok]], device=device),
                        past_key_values=past,
                        use_cache=True,
                    )
                    past = out.past_key_values
                    last_logits = out.logits[:, -1, :]
                    draft_committed += 1

        # 3b. Fire N concurrent /spec_verify requests.
        verify_results: List[Optional[tuple]] = [None] * num_clients

        def do_verify(i: int):
            if metrics[i].error is not None or rids[i] is None:
                return
            t0 = time.time()
            try:
                r = requests.post(
                    f"{server_url}/spec_verify",
                    json={"rid": rids[i], "draft_token_ids": drafts},
                    timeout=120,
                ).json()
                verify_results[i] = (time.time() - t0, r)
            except Exception as e:
                verify_results[i] = (None, {"success": False, "error": repr(e)})

        vthreads = [
            threading.Thread(target=do_verify, args=(i,))
            for i in range(num_clients)
        ]
        for t in vthreads:
            t.start()
        for t in vthreads:
            t.join()

        # 3c. Aggregate responses; pick one to advance trajectory.
        now = time.time()
        primary = None
        for i, vr in enumerate(verify_results):
            if vr is None:
                continue
            dur, r = vr
            if r.get("success"):
                accepted = r["accepted_token_ids"]
                n_new = len(accepted) + 1
                metrics[i].server_step_times.append(dur)
                metrics[i].server_step_tokens.append(n_new)
                metrics[i].inter_token_times.append(
                    (now - last_token_time) / n_new
                )
                metrics[i].total_tokens += n_new
                if primary is None:
                    primary = r
            else:
                metrics[i].error = f"spec_verify: {r.get('error')}"
        last_token_time = now

        if primary is None:
            break  # all alive edges errored this round

        accepted = primary["accepted_token_ids"]
        new_bonus = primary["next_token_id"]
        past = crop_kv(past, d_start + 1 + len(accepted))
        draft_committed = d_start + 1 + len(accepted)
        bonus = new_bonus

        if (
            tokenizer.eos_token_id is not None
            and new_bonus == tokenizer.eos_token_id
        ):
            break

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
    p.add_argument("--device", default="cuda:0")
    p.add_argument(
        "--dtype",
        default="float16",
        choices=["float16", "bfloat16", "float32"],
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
        dtype = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }[args.dtype]
        print(
            f"[edge] loading draft model {args.draft_model} on "
            f"{args.device} ({args.dtype})"
        )
        tokenizer = (
            prompt_tokenizer
            if tokenizer_path == args.draft_model
            else AutoTokenizer.from_pretrained(args.draft_model)
        )
        model = (
            AutoModelForCausalLM.from_pretrained(
                args.draft_model, torch_dtype=dtype
            )
            .to(args.device)
            .eval()
        )

        def run_all() -> List[ClientMetrics]:
            return run_edge_shared_simulation(
                args.server_url,
                model,
                tokenizer,
                args.device,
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
