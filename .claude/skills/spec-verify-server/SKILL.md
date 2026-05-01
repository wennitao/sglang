---
name: spec-verify-server
description: Guide for working on SGLang's speculative-verify-only server — a dedicated server mode that runs ONLY target-model prefill and verify, while edge devices generate draft tokens locally and send them via HTTP. Covers the wire protocol, scheduler integration, DFlash TARGET_VERIFY reuse, KV management, common pitfalls, and the test scripts. Use when adding features to, debugging, or extending this mode.
---

# Speculative-Verify-Only Server

This skill documents a non-standard SGLang deployment mode where the server **does no drafting**: it only runs target-model prefill and verify. Drafts are produced by external clients (edge devices) and shipped over HTTP. Multiple edges hit one server, and the server batches their concurrent verify requests into one `TARGET_VERIFY` forward.

It is gated by the flag `--enable-spec-verify-server` and runs a dedicated event loop instead of the normal generate path. The mode is implemented entirely in [python/sglang/srt/spec_verify_server.py](../../../python/sglang/srt/spec_verify_server.py) plus small wiring touches in scheduler / tokenizer manager / HTTP server.

## When to use this skill

- Adding a new endpoint or extending an existing one (e.g. supporting full rejection sampling instead of greedy acceptance).
- Debugging crashes / illegal memory access / KV leaks in the verify path.
- Updating the protocol (e.g. shipping last-hidden-state back to the edge for EAGLE-style edge drafting).
- Writing or modifying the test scripts under `test/srt/test_spec_verify_server_*.py`.
- Investigating why a request hangs (HTTP holds KV across calls — see "State lifecycle" below).

## Architecture

```
Edge device                                                Server
                                                           ┌────────────────────────┐
[draft model]  ──/spec_init {prompt}─────────────────────▶│ HTTP                   │
               ◀────{rid, first_token_id}────────────────│ TokenizerManager       │
                                                           │ Scheduler              │
[draft K toks] ──/spec_verify {rid, draft_token_ids}─────▶│   ↓ SpecVerifyServer   │
               ◀────{accepted, next_token_id}────────────│   ↓ TARGET_VERIFY fwd  │
                                                           │   ↓ greedy accept     │
[draft K toks] ──/spec_verify ...──────────────────────────│   ↓ free rejected KV  │
               ◀────...                                    │                        │
               ──/spec_finish {rid}──────────────────────▶│                        │
                                                           └────────────────────────┘
```

Multiple edges concurrent → multiple `/spec_verify` calls on the same scheduler tick → batched into one TARGET_VERIFY forward.

### File map

| File | What it owns |
|---|---|
| [python/sglang/srt/spec_verify_server.py](../../../python/sglang/srt/spec_verify_server.py) | `SpecVerifyServer` class. Per-tick batched processing of pending inits and verifies. KV management. |
| [python/sglang/srt/managers/io_struct.py](../../../python/sglang/srt/managers/io_struct.py) | `SpecInitReqInput/Output`, `SpecVerifyReqInput/Output`, `SpecFinishReqInput/Output` (all `BaseReq`). |
| [python/sglang/srt/managers/scheduler.py](../../../python/sglang/srt/managers/scheduler.py) | Instantiates `SpecVerifyServer` if flag is set. Adds 3 dispatcher entries. `event_loop_spec_verify_server()`. `dispatch_event_loop` routes to it when flag is on. |
| [python/sglang/srt/managers/tokenizer_manager.py](../../../python/sglang/srt/managers/tokenizer_manager.py) | `spec_verify_futures` map keyed by rid. `_handle_spec_verify_output` (one handler for all 3 response types, dispatched by rid). |
| [python/sglang/srt/managers/tokenizer_control_mixin.py](../../../python/sglang/srt/managers/tokenizer_control_mixin.py) | Async wrappers `spec_init`, `spec_verify`, `spec_finish` and the shared `_spec_send_and_wait`. |
| [python/sglang/srt/entrypoints/http_server.py](../../../python/sglang/srt/entrypoints/http_server.py) | `POST /spec_init`, `POST /spec_verify`, `POST /spec_finish`. |
| [python/sglang/srt/server_args.py](../../../python/sglang/srt/server_args.py) | `enable_spec_verify_server` field + `--enable-spec-verify-server` CLI flag. |

## Wire protocol

```
POST /spec_init    { input_ids | text, sampling_params? }
                   → { rid, first_token_id, prompt_len, success, error? }

POST /spec_verify  { rid, draft_token_ids: [K] }
                   → { rid, accepted_token_ids: [n], next_token_id, finished, success, error? }

POST /spec_finish  { rid }
                   → { rid, success, error? }
```

### Protocol math

After `/spec_init`: server runs prefill, samples bonus token `b0` from the **last logit**, and **does not** commit `b0` to KV. Server holds `kv_len = prompt_len`, `pending_token = b0`. Returns `b0` as the seed for the edge's draft model.

For each `/spec_verify` call with `K` draft tokens `[d_1, ..., d_K]`:

1. Server extends with `[pending_token, d_1, ..., d_K]` — that's K+1 tokens.
2. Forward in `TARGET_VERIFY` mode → `K+1` per-position logits per request.
3. Greedy acceptance: `n` = largest prefix where `argmax(logit[i]) == d_{i+1}` for `i = 0..n-1`.
4. New bonus = `argmax(logit[n])` (if `n < K`) else `argmax(logit[K])` (if all accepted).
5. Server commits KV for `pending_token + d_1..d_n` (i.e. `n+1` tokens), frees the `K-n` slots allocated for rejected drafts. New `kv_len += n+1`. New `pending_token` = bonus.

Edge gets back `accepted_token_ids = [d_1..d_n]` and `next_token_id = bonus`. The bonus seeds the next round of local drafting.

## Implementation guts

### Why DFlash's `TARGET_VERIFY` and not a custom path

- We need **K+1 logits per request in one forward**. Normal `EXTEND` mode only returns the last logit.
- DFlash already runs verify with `ForwardMode.TARGET_VERIFY` over a **flat** (non-tree) verify block, which is exactly our shape. EAGLE is tree-shaped and would over-couple.
- We reuse `DFlashVerifyInput.prepare_for_verify(batch, page_size)`. It allocates the K+1 new KV slots, updates `req_to_token_pool[req_pool_idx, prefix_len:prefix_len+K+1]`, and builds the causal `custom_mask` (or skips it for backends that build their own).
- `resolve_dflash_verify_mask_policy(attn_backend)` decides whether to build the explicit mask.

### Critical setup invariants for the verify forward

The verify forward in `_run_verify_group` is fragile — get any of these wrong and the kernel reads OOB memory:

1. **Do NOT call `prepare_for_extend`.** It sets `batch.seq_lens` to the **post-extend** length. The attention backend's TARGET_VERIFY path expects `seq_lens` to be the **prefix** length; it adds `draft_token_num` itself in `generate_attn_arg_prefill`. If you double-add, the attention kernel reads garbage and you get an illegal memory access (intermittent on bs=1, reliable on bs>1).
2. **Set `batch.forward_mode = TARGET_VERIFY` BEFORE calling `prepare_for_verify`.** That helper checks `batch.forward_mode.is_idle()` and crashes on `None`.
3. **Manually populate** `seq_lens`, `seq_lens_cpu`, `seq_lens_sum`, `req_pool_indices` on the batch (since we skip `prepare_for_extend`).
4. **Construct `SamplingBatchInfo` manually**: `SamplingBatchInfo.from_schedule_batch(batch, vocab_size)` (signature is `(batch, vocab_size)` — no kwargs).
5. **Uniform `K` across the batch.** `DFlashVerifyInput.draft_token_num` is one int per batch. Group concurrent verify ops by K and run one forward per group.

### CUDA graph constraint on K

The verify CUDA graph is captured for a **fixed** `num_tokens_per_batch = speculative_num_draft_tokens`. Every `/spec_verify` request must extend by exactly this many tokens. Since we extend with `[pending_token] + drafts`, that means **`len(draft_token_ids) == speculative_num_draft_tokens - 1`** is mandatory. `SpecVerifyServer.handle_verify` validates this up-front and returns a clear error.

### KV management per round

Per request, per round:
- Allocate `K+1` slots via `prepare_for_verify` (it calls `alloc_token_slots` or `alloc_paged_token_slots_extend`).
- After greedy accept with `n` accepted drafts, keep slots `[0 .. n]` (= `n+1` slots: pending + n accepted). Free slots `[n+1 .. K]`.
- Slots for this request live at `batch.out_cache_loc[i*(K+1) : (i+1)*(K+1)]`.
- `req_to_token_pool` entries past `kv_len + n + 1` are abandoned but harmless — next round's `prepare_for_verify` overwrites them via `assign_req_to_token_pool_func`.

### State lifecycle / leaks

- A held request's KV stays alive until `/spec_finish`. **There is no idle timeout** — clients that disconnect leak KV. Real-world deployments need a GC. Search `_HeldReq` in `spec_verify_server.py` to add one.
- `_free_held` calls `req_to_token_pool.free(held.req)` — note it takes a `Req`, not the int `req_pool_idx` (which it nulls on the Req). Passing an int crashes with `'int' object has no attribute 'req_pool_idx'`.

## How to launch the server

The server requires `--speculative-algorithm DFLASH` so the attention backend is initialized for `TARGET_VERIFY`. The bundled draft model is loaded but never invoked. Removing this requirement is a TODO (it'd need bypassing `DraftWorkerClass` initialization while still configuring the attention backend).

```bash
python -m sglang.launch_server \
  --model-path Qwen/Qwen3-8B \
  --enable-spec-verify-server \
  --speculative-algorithm DFLASH \
  --speculative-draft-model-path Qwen/Qwen3-1.7B \
  --speculative-num-draft-tokens 16 \
  --port 30000
```

`--speculative-num-draft-tokens N` fixes the per-request K to `N - 1`.

## Tests

Three test scripts live in `test/srt/`:

| Script | What it exercises |
|---|---|
| [test/srt/test_spec_verify_server_client.py](../../../test/srt/test_spec_verify_server_client.py) | Single-edge wire-protocol smoke test. Sends arbitrary draft tokens (random or echo) — does NOT run a draft model. Use to verify the HTTP path works after changes to request types or serialization. |
| [test/srt/test_spec_verify_server_with_draft.py](../../../test/srt/test_spec_verify_server_with_draft.py) | One real edge running a real draft model (e.g. Qwen3-1.7B) against the server. End-to-end correctness with realistic accept rates. |
| [test/srt/test_spec_verify_server_batch.py](../../../test/srt/test_spec_verify_server_batch.py) | N concurrent edges, each with own draft KV state, hitting `/spec_verify` in parallel. Tests server-side batching. |
| [test/srt/test_spec_verify_server_benchmark.py](../../../test/srt/test_spec_verify_server_benchmark.py) | TTFT / TPOT / throughput comparison between **edge mode** (this server) and **server mode** (vanilla SGLang spec decoding). Edge mode uses a *shared-draft simulation*: one local draft trajectory drives N virtual edges that all send the same drafts to N distinct rids, isolating server batching from local-GPU contention. Fixed-length prompt (default 256 tokens) for apples-to-apples comparison. |

### Running the benchmark

Same script, two server launches:

```bash
# Edge mode (verify-only server)
python -m sglang.launch_server --model-path Qwen/Qwen3-8B \
  --enable-spec-verify-server --speculative-algorithm DFLASH \
  --speculative-draft-model-path Qwen/Qwen3-1.7B \
  --speculative-num-draft-tokens 16 --port 30000

python test/srt/test_spec_verify_server_benchmark.py --mode edge \
  --num-clients 8 --num-draft-tokens 16 --max-tokens 256

# Server mode (vanilla spec decoding)
python -m sglang.launch_server --model-path Qwen/Qwen3-8B \
  --speculative-algorithm DFLASH \
  --speculative-draft-model-path Qwen/Qwen3-1.7B \
  --speculative-num-draft-tokens 16 --port 30000

python test/srt/test_spec_verify_server_benchmark.py --mode server \
  --num-clients 8 --max-tokens 256
```

Metrics reported: `TTFT` (median/p95/mean), `TPOT (e2e)`, `TPOT (server)` (edge mode only — server-only step time per token, the apples-to-apples number vs server mode), `Throughput` aggregate and per-client.

## Common errors / debugging

| Symptom | Likely cause | Fix |
|---|---|---|
| `SamplingParams.verify() missing 1 required positional argument: 'vocab_size'` | Old version of the code, missed signature update | `sp.verify(self.model_config.vocab_size)` |
| `'int' object has no attribute 'req_pool_idx'` in `_free_held` | Passed `req_pool_idx` (int) to `req_to_token_pool.free()` | Pass the `Req` object: `self.req_to_token_pool.free(held.req)` |
| `tensor a (16) ... tensor b (5)` at `_grouped_foreach_copy_` during forward | K+1 mismatched the CUDA-graph-captured `num_tokens_per_batch` | Set client K so `K+1 == --speculative-num-draft-tokens` |
| `'NoneType' object has no attribute 'is_idle'` in `prepare_for_verify` | `forward_mode` set after instead of before `prepare_for_verify` | Set `batch.forward_mode = ForwardMode.TARGET_VERIFY` first |
| `SamplingBatchInfo.from_schedule_batch() got an unexpected keyword argument 'enable_overlap_schedule'` | Wrong call signature | It's `from_schedule_batch(batch, vocab_size)` — positional only |
| CUDA illegal memory access on bs > 1 (worked for bs=1) | Called `prepare_for_extend` and overrode `forward_mode` after; `seq_lens` ended up being post-extend instead of prefix | Skip `prepare_for_extend`. Build batch fields manually + call `DFlashVerifyInput.prepare_for_verify` directly. |
| Server response varies in `http_worker_ipc` per call | Normal — `tokenizer_worker_num > 1` round-robins requests across workers | Only the listen port matters to clients |

## Known PoC limitations

These are in scope for follow-up work; this skill should be updated when they're addressed.

- **Greedy acceptance only.** Full rejection sampling needs the edge to ship draft probabilities (`SpecVerifyReqInput.draft_distributions` field exists but is unused). The acceptance kernel needs to be replaced with one that takes `(target_logits, draft_distributions, draft_token_ids)`.
- **`--speculative-algorithm DFLASH` is required** to load the attention backend's TARGET_VERIFY paths. The actual DFlash draft model is wasted memory. Removing this would require initializing the spec attention backend without instantiating `DraftWorkerClass`.
- **No idle-timeout / KV GC.** Disconnected edges leak KV until `/spec_finish` is called.
- **One outstanding op per rid.** Concurrent `/spec_verify` calls on the same rid in `tokenizer_control_mixin._spec_send_and_wait` will clobber each other's future. Document or enforce.
- **Single-tokenizer assumption.** `/spec_init` accepts `text` only when `tokenizer_manager.tokenizer is not None`. With `--skip-tokenizer-init`, callers must send `input_ids`.
- **No support for batched `/spec_init`** in [SpecVerifyServer._run_init_batch](../../../python/sglang/srt/spec_verify_server.py) — inits are processed one at a time. For high-concurrency edge spin-up this should be a single batched prefill.
- **EAGLE-style drafting on the edge needs hidden-state return.** If you ever want the edge to run EAGLE rather than a plain LM, `/spec_verify` would need to ship the last-token hidden state back, mirroring what `disagg_prefill` does (see [disaggregation/prefill.py:530](../../../python/sglang/srt/disaggregation/prefill.py#L530)).

## Where to read for context

- DFlash flat verify primitive: [python/sglang/srt/speculative/dflash_info.py:148](../../../python/sglang/srt/speculative/dflash_info.py#L148) (`DFlashVerifyInput`)
- Attention backend dispatch reading `seq_lens` for verify: [python/sglang/srt/layers/attention/flashinfer_backend.py:1273](../../../python/sglang/srt/layers/attention/flashinfer_backend.py#L1273)
- Mask policy resolver: [python/sglang/srt/speculative/dflash_utils.py:92](../../../python/sglang/srt/speculative/dflash_utils.py#L92) (`resolve_dflash_verify_mask_policy`)
- Reference for how PD-disaggregation ships hidden state from prefill→decode (relevant if extending to EAGLE-style edges): [python/sglang/srt/disaggregation/prefill.py:530](../../../python/sglang/srt/disaggregation/prefill.py#L530)
