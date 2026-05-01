"""Batched edge-devices test for the speculative-verify-only server.

Simulates N concurrent edge devices, each running the same small draft model
locally and hitting the central server's /spec_verify endpoint at the same
time. Confirms the server actually batches concurrent verify requests into a
single TARGET_VERIFY forward pass.

Each edge has its own prompt and its own local draft KV cache. Per round:
  1. Each edge generates K drafts using the local draft model (sequentially).
  2. All N /spec_verify requests are fired in parallel via threads.
  3. Each edge trims its local KV to match what the server committed.

If the server is correctly batching, you should see ~N requests resolved in
roughly the time of one forward pass, not N times the time.

Usage:
    # Server (start once):
    python -m sglang.launch_server \
        --model-path Qwen/Qwen3-8B \
        --enable-spec-verify-server \
        --speculative-algorithm DFLASH \
        --speculative-draft-model-path Qwen/Qwen3-1.7B \
        --speculative-num-draft-tokens 16 \
        --port 30000

    # Client (this script — runs Qwen3-1.7B locally for ALL edges):
    python test/srt/test_spec_verify_server_batch.py \
        --num-edges 4 \
        --num-draft-tokens 16
"""

import argparse
import concurrent.futures
import time
from dataclasses import dataclass, field
from typing import Any, List, Optional

import requests
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


DEFAULT_PROMPTS = [
    "Explain why the sky is blue, in one paragraph.",
    "Write a haiku about autumn leaves.",
    "List three reasons why exercise is healthy.",
    "What is the capital of France, and what is it famous for?",
    "Describe the plot of Romeo and Juliet briefly.",
    "How does photosynthesis work? Be concise.",
    "Name three programming languages and one strength of each.",
    "What is the difference between a meteor and a meteorite?",
]


def crop_kv(past_kv, target_len: int):
    """Trim each layer's KV cache to `target_len` along the sequence dim."""
    if hasattr(past_kv, "crop"):
        past_kv.crop(target_len)
        return past_kv
    new = []
    for k, v in past_kv:
        new.append(
            (
                k[..., :target_len, :].contiguous(),
                v[..., :target_len, :].contiguous(),
            )
        )
    return tuple(new)


def http_post(url: str, payload: dict, timeout: float = 120.0):
    r = requests.post(url, json=payload, timeout=timeout)
    r.raise_for_status()
    return r.json()


@dataclass
class EdgeState:
    """Per-edge state: rid, current bonus token, draft model KV cache."""

    edge_id: int
    prompt: str
    rid: str
    bonus: int
    past: Any  # transformers Cache or tuple
    draft_committed: int
    generated: List[int] = field(default_factory=list)
    total_drafts: int = 0
    total_accepted: int = 0
    finished: bool = False
    finish_reason: Optional[str] = None


def init_edges(
    server_url: str,
    model,
    tokenizer,
    device: str,
    prompts: List[str],
) -> List[EdgeState]:
    """For each prompt, /spec_init on the server and prefill the local draft."""
    edges: List[EdgeState] = []
    for i, prompt in enumerate(prompts):
        prompt_ids = tokenizer.encode(prompt)
        init = http_post(
            f"{server_url}/spec_init",
            {"input_ids": prompt_ids, "sampling_params": {"temperature": 0.0}},
        )
        if not init["success"]:
            print(f"[edge {i}] /spec_init failed: {init}")
            continue
        with torch.inference_mode():
            out = model(
                torch.tensor([prompt_ids], device=device), use_cache=True
            )
        edge = EdgeState(
            edge_id=i,
            prompt=prompt,
            rid=init["rid"],
            bonus=init["first_token_id"],
            past=out.past_key_values,
            draft_committed=len(prompt_ids),
            generated=[init["first_token_id"]],
        )
        edges.append(edge)
        print(
            f"[edge {i}] init ok: rid={edge.rid[:8]}... "
            f"prompt_len={len(prompt_ids)} first_token="
            f"{tokenizer.decode([edge.bonus])!r}"
        )
    return edges


def generate_drafts_for_edge(
    edge: EdgeState, model, device: str, K: int
) -> tuple:
    """Forward bonus through draft, then greedily generate K drafts.

    Returns (drafts, d_start) where d_start is the KV length BEFORE this
    round (so the trim target after verify is d_start + 1 + len(accepted)).
    """
    d_start = edge.draft_committed
    with torch.inference_mode():
        out = model(
            torch.tensor([[edge.bonus]], device=device),
            past_key_values=edge.past,
            use_cache=True,
        )
        edge.past = out.past_key_values
        last_logits = out.logits[:, -1, :]
    edge.draft_committed = d_start + 1

    drafts = []
    with torch.inference_mode():
        for k in range(K):
            tok = int(torch.argmax(last_logits).item())
            drafts.append(tok)
            if k < K - 1:
                out = model(
                    torch.tensor([[tok]], device=device),
                    past_key_values=edge.past,
                    use_cache=True,
                )
                edge.past = out.past_key_values
                last_logits = out.logits[:, -1, :]
                edge.draft_committed += 1
    return drafts, d_start


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--server-url", default="http://127.0.0.1:30000")
    p.add_argument("--draft-model", default="Qwen/Qwen3-1.7B")
    p.add_argument(
        "--num-edges",
        type=int,
        default=4,
        help="Number of concurrent edge devices to simulate.",
    )
    p.add_argument(
        "--num-draft-tokens",
        type=int,
        default=16,
        help="Must match the server's --speculative-num-draft-tokens.",
    )
    p.add_argument("--max-rounds", type=int, default=24)
    p.add_argument("--device", default="cuda:0")
    p.add_argument(
        "--dtype",
        default="float16",
        choices=["float16", "bfloat16", "float32"],
    )
    p.add_argument(
        "--prompts",
        nargs="*",
        default=None,
        help="Optional explicit prompts; otherwise uses defaults.",
    )
    args = p.parse_args()

    K = args.num_draft_tokens - 1

    if args.prompts:
        prompts = args.prompts[: args.num_edges]
    else:
        # Cycle through defaults if num_edges > len(DEFAULT_PROMPTS).
        prompts = [
            DEFAULT_PROMPTS[i % len(DEFAULT_PROMPTS)] for i in range(args.num_edges)
        ]

    dtype = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[args.dtype]

    print(f"[draft] loading {args.draft_model} on {args.device} ({args.dtype})")
    tokenizer = AutoTokenizer.from_pretrained(args.draft_model)
    model = (
        AutoModelForCausalLM.from_pretrained(args.draft_model, torch_dtype=dtype)
        .to(args.device)
        .eval()
    )

    print(f"[main] simulating {args.num_edges} concurrent edges, K={K}")
    edges = init_edges(args.server_url, model, tokenizer, args.device, prompts)
    if not edges:
        return

    eos_token_id = tokenizer.eos_token_id
    t_start = time.time()

    try:
        for r_idx in range(args.max_rounds):
            active = [e for e in edges if not e.finished]
            if not active:
                print("[main] all edges finished.")
                break

            # 1) Sequentially generate drafts for each active edge.
            drafts_by_edge: List[tuple] = []
            t_draft = time.time()
            for edge in active:
                drafts_by_edge.append(generate_drafts_for_edge(edge, model, args.device, K))
            draft_ms = (time.time() - t_draft) * 1000

            # 2) Fire all /spec_verify requests in parallel.
            t_verify = time.time()
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=len(active)
            ) as ex:
                futures = []
                for edge, (drafts, _) in zip(active, drafts_by_edge):
                    futures.append(
                        ex.submit(
                            http_post,
                            f"{args.server_url}/spec_verify",
                            {"rid": edge.rid, "draft_token_ids": drafts},
                        )
                    )
                responses = [f.result() for f in futures]
            verify_ms = (time.time() - t_verify) * 1000

            # 3) Update each edge's state from the response.
            line_summaries = []
            for edge, (drafts, d_start), resp in zip(
                active, drafts_by_edge, responses
            ):
                if not resp["success"]:
                    edge.finished = True
                    edge.finish_reason = f"verify_error: {resp.get('error')}"
                    line_summaries.append(f"E{edge.edge_id}:ERR")
                    continue
                accepted = resp["accepted_token_ids"]
                new_bonus = resp["next_token_id"]
                target_len = d_start + 1 + len(accepted)
                edge.past = crop_kv(edge.past, target_len)
                edge.draft_committed = target_len
                edge.generated.extend(accepted)
                edge.generated.append(new_bonus)
                edge.bonus = new_bonus
                edge.total_drafts += K
                edge.total_accepted += len(accepted)
                if eos_token_id is not None and new_bonus == eos_token_id:
                    edge.finished = True
                    edge.finish_reason = "eos"
                line_summaries.append(f"E{edge.edge_id}:{len(accepted)}/{K}")

            print(
                f"[round {r_idx:>3}] active={len(active)} "
                f"draft={draft_ms:>6.1f}ms verify={verify_ms:>6.1f}ms  "
                + " ".join(line_summaries)
            )
    finally:
        # Best-effort cleanup of all rids on the server.
        for edge in edges:
            try:
                http_post(
                    f"{args.server_url}/spec_finish",
                    {"rid": edge.rid},
                    timeout=10,
                )
            except Exception as e:
                print(f"[edge {edge.edge_id}] /spec_finish failed: {e}")

    wall = time.time() - t_start
    print()
    print("=" * 70)
    total_d = sum(e.total_drafts for e in edges)
    total_a = sum(e.total_accepted for e in edges)
    rate = total_a / max(1, total_d)
    n_gen = sum(len(e.generated) for e in edges)
    print(
        f"Edges={len(edges)}  rounds≈{args.max_rounds}  wall={wall:.2f}s  "
        f"tokens_out={n_gen}  ({n_gen/wall:.1f} tok/s aggregate)"
    )
    print(f"Aggregate accept rate: {total_a}/{total_d} = {rate*100:.1f}%")
    print()
    for edge in edges:
        finish = edge.finish_reason or "max_rounds"
        text = tokenizer.decode(
            tokenizer.encode(edge.prompt) + edge.generated
        )
        print(
            f"--- edge {edge.edge_id} (rid={edge.rid[:8]}, "
            f"finished={finish}, "
            f"{edge.total_accepted}/{edge.total_drafts} "
            f"= {100*edge.total_accepted/max(1,edge.total_drafts):.1f}%) ---"
        )
        print(repr(text))


if __name__ == "__main__":
    main()
