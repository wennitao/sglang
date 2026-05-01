"""End-to-end speculative decoding with a real (small) draft model on the
client side and the SGLang spec-verify-only server on the other end.

This simulates an edge device: the small model generates K draft tokens per
round and ships them to the central server for verification. After each round
the local draft KV cache is trimmed to match whatever the server committed.

Usage:
    # Server (target model):
    python -m sglang.launch_server \
        --model-path Qwen/Qwen3-8B \
        --enable-spec-verify-server \
        --speculative-algorithm DFLASH \
        --speculative-draft-model-path Qwen/Qwen3-1.7B \
        --speculative-num-draft-tokens 16 \
        --port 30000

    # Client (this script — runs Qwen3-1.7B locally as the draft):
    python test/srt/test_spec_verify_server_with_draft.py \
        --num-draft-tokens 16 \
        --prompt "Explain why the sky is blue, in one paragraph."

Tokenizers must agree across draft and target — pick a draft model from the
same family as the target.
"""

import argparse
import time

import requests
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def crop_kv(past_kv, target_len: int):
    """Trim each layer's KV cache to `target_len` positions along the seq dim.

    Handles both transformers' DynamicCache (in-place .crop) and the legacy
    tuple-of-tuples format.
    """
    if hasattr(past_kv, "crop"):
        past_kv.crop(target_len)
        return past_kv
    new = []
    for k, v in past_kv:
        new.append((k[..., :target_len, :].contiguous(), v[..., :target_len, :].contiguous()))
    return tuple(new)


def http_post(url: str, payload: dict, timeout: float = 120.0):
    r = requests.post(url, json=payload, timeout=timeout)
    r.raise_for_status()
    return r.json()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--server-url", default="http://127.0.0.1:30000")
    p.add_argument("--draft-model", default="Qwen/Qwen3-1.7B")
    p.add_argument(
        "--prompt",
        default="Explain why the sky is blue, in one paragraph.",
    )
    p.add_argument(
        "--num-draft-tokens",
        type=int,
        default=16,
        help=(
            "Must match the server's --speculative-num-draft-tokens. "
            "Each /spec_verify call sends K = N-1 drafts; the server "
            "extends by N tokens (held pending + K drafts)."
        ),
    )
    p.add_argument("--max-rounds", type=int, default=32)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    args = p.parse_args()

    K = args.num_draft_tokens - 1  # drafts per /spec_verify call

    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[
        args.dtype
    ]

    print(f"[draft] loading {args.draft_model} on {args.device} ({args.dtype})")
    tokenizer = AutoTokenizer.from_pretrained(args.draft_model)
    model = (
        AutoModelForCausalLM.from_pretrained(args.draft_model, torch_dtype=dtype)
        .to(args.device)
        .eval()
    )

    prompt_ids = tokenizer.encode(args.prompt)
    print(f"[draft] prompt: {args.prompt!r}  ->  {len(prompt_ids)} tokens")

    # ---- Server-side prefill ----
    init = http_post(
        f"{args.server_url}/spec_init",
        {"input_ids": prompt_ids, "sampling_params": {"temperature": 0.0}},
    )
    if not init["success"]:
        print(f"[server] /spec_init failed: {init}")
        return
    rid = init["rid"]
    bonus = init["first_token_id"]
    print(
        f"[server] /spec_init ok: rid={rid} first_token={bonus} "
        f"({tokenizer.decode([bonus])!r})"
    )

    # ---- Draft-side prefill (in parallel, since both have the same prompt) ----
    with torch.inference_mode():
        x = torch.tensor([prompt_ids], device=args.device)
        out = model(x, use_cache=True)
        past = out.past_key_values
    # `draft_committed` = number of tokens currently in the draft KV cache.
    draft_committed = len(prompt_ids)

    # ---- Verify rounds ----
    generated = [bonus]
    total_drafts = 0
    total_accepted = 0
    eos_token_id = tokenizer.eos_token_id
    t_start = time.time()

    try:
        for r_idx in range(args.max_rounds):
            d_start = draft_committed

            # 1) Extend draft KV with the bonus token, capture its logit.
            with torch.inference_mode():
                out = model(
                    torch.tensor([[bonus]], device=args.device),
                    past_key_values=past,
                    use_cache=True,
                )
                past = out.past_key_values
                last_logits = out.logits[:, -1, :]
            draft_committed = d_start + 1

            # 2) Greedily generate K drafts. We forward d_1..d_{K-1} (we don't
            #    need d_K's KV since we're done after this round's drafts).
            drafts = []
            with torch.inference_mode():
                for k in range(K):
                    tok = int(torch.argmax(last_logits).item())
                    drafts.append(tok)
                    if k < K - 1:
                        out = model(
                            torch.tensor([[tok]], device=args.device),
                            past_key_values=past,
                            use_cache=True,
                        )
                        past = out.past_key_values
                        last_logits = out.logits[:, -1, :]
                        draft_committed += 1
            # After the loop: draft KV covers d_start tokens + bonus + d_1..d_{K-1}
            # i.e. draft_committed == d_start + K  (1 for bonus + K-1 for forwards)

            # 3) Send drafts to the server for verification.
            t0 = time.time()
            resp = http_post(
                f"{args.server_url}/spec_verify",
                {"rid": rid, "draft_token_ids": drafts},
            )
            verify_ms = (time.time() - t0) * 1000
            if not resp["success"]:
                print(f"[round {r_idx}] verify error: {resp}")
                break
            accepted = resp["accepted_token_ids"]
            new_bonus = resp["next_token_id"]

            # 4) Trim draft KV to match what the server committed:
            #    server's KV after verify = d_start + bonus + accepted
            #    => target draft KV length = d_start + 1 + len(accepted)
            target_len = d_start + 1 + len(accepted)
            past = crop_kv(past, target_len)
            draft_committed = target_len

            generated.extend(accepted)
            generated.append(new_bonus)
            bonus = new_bonus
            total_drafts += K
            total_accepted += len(accepted)

            print(
                f"[round {r_idx:>3}] {len(accepted):>2}/{K} accepted "
                f"verify={verify_ms:>6.1f}ms "
                f"text={tokenizer.decode(accepted + [new_bonus])!r}"
            )

            if eos_token_id is not None and new_bonus == eos_token_id:
                print("[round] hit EOS, stopping.")
                break
    finally:
        try:
            http_post(f"{args.server_url}/spec_finish", {"rid": rid}, timeout=10)
        except Exception as e:
            print(f"[server] /spec_finish failed: {e}")

    wall = time.time() - t_start
    n_gen = len(generated)
    accept_rate = total_accepted / max(1, total_drafts)

    print()
    print("=" * 60)
    print(f"Accept rate : {total_accepted}/{total_drafts} = {accept_rate*100:.1f}%")
    print(f"Tokens out  : {n_gen}  in {wall:.2f}s  ({n_gen/wall:.1f} tok/s wall)")
    print(f"Output      : {tokenizer.decode(prompt_ids + generated)!r}")


if __name__ == "__main__":
    main()
