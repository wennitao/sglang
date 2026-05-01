"""Manual smoke test for the speculative-verify-only server.

This script simulates an edge device: it calls /spec_init to prime a request,
then loops calling /spec_verify with random or hand-picked draft tokens and
prints the accept rate. Use as a sanity check that the wire protocol works
end-to-end — it does NOT actually run a draft model.

Usage:
    # Server (in one terminal):
    python -m sglang.launch_server \
        --model-path Qwen/Qwen2.5-0.5B-Instruct \
        --enable-spec-verify-server \
        --speculative-algorithm DFLASH \
        --speculative-draft-model-path Qwen/Qwen2.5-0.5B-Instruct \
        --speculative-num-draft-tokens 4 \
        --port 30000

    # Client (this script):
    python test/srt/test_spec_verify_server_client.py
"""

import argparse
import random
import time

import requests


def spec_init(base_url: str, prompt: str):
    r = requests.post(
        f"{base_url}/spec_init",
        json={"text": prompt, "sampling_params": {"temperature": 0.0}},
        timeout=120,
    )
    r.raise_for_status()
    return r.json()


def spec_verify(base_url: str, rid: str, draft_token_ids):
    r = requests.post(
        f"{base_url}/spec_verify",
        json={"rid": rid, "draft_token_ids": list(draft_token_ids)},
        timeout=60,
    )
    r.raise_for_status()
    return r.json()


def spec_finish(base_url: str, rid: str):
    r = requests.post(
        f"{base_url}/spec_finish",
        json={"rid": rid},
        timeout=10,
    )
    r.raise_for_status()
    return r.json()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", default="http://127.0.0.1:30000")
    p.add_argument("--prompt", default="The capital of France is")
    p.add_argument("--rounds", type=int, default=8)
    p.add_argument(
        "--k",
        type=int,
        default=15,
        help=(
            "draft tokens per round. Must equal "
            "(--speculative-num-draft-tokens - 1) on the server, since the "
            "server extends by K+1 tokens (held pending + K drafts) and the "
            "verify CUDA graph is captured for that exact size."
        ),
    )
    p.add_argument(
        "--draft-mode",
        choices=["random", "echo"],
        default="random",
        help=(
            "random: send random vocab tokens (mostly rejected; "
            "proves the wire). echo: keep sending the next_token "
            "from the last response (always accepted; trivially valid)."
        ),
    )
    p.add_argument("--vocab-size", type=int, default=152064)
    args = p.parse_args()

    print(f"[init] prompt={args.prompt!r}")
    init = spec_init(args.base_url, args.prompt)
    print(f"[init] resp={init}")
    if not init.get("success"):
        return
    rid = init["rid"]
    bonus = init["first_token_id"]

    total_drafts = 0
    total_accepted = 0
    generated = [bonus]

    try:
        for r in range(args.rounds):
            if args.draft_mode == "random":
                drafts = [random.randint(0, args.vocab_size - 1) for _ in range(args.k)]
            else:
                # Echo: send the bonus token K times. Trivially accepted by
                # greedy target if the model would also pick that token.
                drafts = [bonus] * args.k
            t0 = time.time()
            resp = spec_verify(args.base_url, rid, drafts)
            dt = (time.time() - t0) * 1000
            if not resp.get("success"):
                print(f"[round {r}] ERROR: {resp}")
                break
            accepted = resp["accepted_token_ids"]
            bonus = resp["next_token_id"]
            generated.extend(accepted)
            generated.append(bonus)
            total_drafts += args.k
            total_accepted += len(accepted)
            print(
                f"[round {r}] drafts={drafts} accepted={accepted} "
                f"next={bonus} ({dt:.1f} ms)"
            )
    finally:
        fin = spec_finish(args.base_url, rid)
        print(f"[finish] {fin}")

    if total_drafts:
        print(
            f"\nAccept rate: {total_accepted}/{total_drafts} "
            f"= {100*total_accepted/total_drafts:.1f}%"
        )
    print(f"Generated tokens: {generated}")


if __name__ == "__main__":
    main()
