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

The server requires `--speculative-algorithm DFLASH` so the attention backend is initialized for `TARGET_VERIFY`. The bundled draft model is loaded but never invoked by the verify path. Removing this requirement is a TODO (it'd need bypassing `DraftWorkerClass` initialization while still configuring the attention backend).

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

### Mixed-workload mode (verify-only + normal /generate on the same server)

The dedicated event loop ([scheduler.py:event_loop_spec_verify_server](../../../python/sglang/srt/managers/scheduler.py)) runs *both* spec-verify endpoints and normal `/generate` requests on the same scheduler tick. Per tick: spec-verify work runs first (low latency for held reqs), then a normal generate batch runs from `waiting_queue`. Both paths share `req_to_token_pool` and the KV allocator. Useful for evaluating contention: e.g., TTFT/TPOT of normal `/generate` while N edges concurrently issue `/spec_verify`.

When `--speculative-algorithm` is enabled, normal `/generate` requests run with **full server-side spec decoding** (draft + verify on the server), so a single server can simultaneously serve "edge devices that bring their own drafts" and "regular clients that don't." There's no separate flag — mixed mode is automatic any time `--enable-spec-verify-server` is set.

Caveats:
- Held spec reqs hold KV slots until `/spec_finish`. With many concurrent edges, this reduces budget for normal batches → make sure clients call `/spec_finish` eagerly, or wait for the idle-timeout TODO.
- The watchdog/eviction logic only knows about `running_batch`, not held spec reqs. Memory accounting may be slightly off.
- Spec-verify forward + normal batch run sequentially within a tick, so spec-verify forwards add to the per-tick latency for normal `/generate`.

## Tests

Test scripts live in `test/srt/`:

| Script | What it exercises |
|---|---|
| [test/srt/test_spec_verify_server_client.py](../../../test/srt/test_spec_verify_server_client.py) | Single-edge wire-protocol smoke test. Sends arbitrary draft tokens (random or echo) — does NOT run a draft model. Use to verify the HTTP path works after changes to request types or serialization. |
| [test/srt/test_spec_verify_server_with_draft.py](../../../test/srt/test_spec_verify_server_with_draft.py) | One real edge running a real draft model (e.g. Qwen3-1.7B) against the server. End-to-end correctness with realistic accept rates. |
| [test/srt/test_spec_verify_server_batch.py](../../../test/srt/test_spec_verify_server_batch.py) | N concurrent edges, each with own draft KV state, hitting `/spec_verify` in parallel. Tests server-side batching. |
| [test/srt/test_spec_verify_server_benchmark.py](../../../test/srt/test_spec_verify_server_benchmark.py) | TTFT / TPOT / throughput comparison between **edge mode** (this server, drafts produced by a *separate* SGLang draft server on its own GPU) and **server mode** (vanilla SGLang spec decoding, draft + verify co-located). Per-edge trajectories — each edge tracks its own committed token list and gets its own drafts; the draft server batches all N draft generations per round. Fixed-length prompt (default 256 tokens) for apples-to-apples comparison. |
| [test/srt/test_spec_verify_server_mixed_sweep.py](../../../test/srt/test_spec_verify_server_mixed_sweep.py) | Mixed-workload sweep against ONE mixed-mode server: varies the split between `/generate` clients (server-side spec decoding) and `/spec_verify` edges (drafts from a separate draft server) and reports each side's TTFT / TPOT independently plus aggregate throughput. Reuses the per-client runners from the benchmark script via `sys.path`. Use to evaluate **contention** when both workload classes share the same target GPU. |

### Running the benchmark

Edge mode needs **two SGLang servers** (target on GPU 0, draft on GPU 1):

```bash
# Verify-only target server
python -m sglang.launch_server --model-path Qwen/Qwen3-8B \
  --enable-spec-verify-server --speculative-algorithm DFLASH \
  --speculative-draft-model-path Qwen/Qwen3-1.7B \
  --speculative-num-draft-tokens 16 \
  --base-gpu-id 0 --port 30000

# Draft server (plain /generate; --skip-tokenizer-init removes detok overhead)
python -m sglang.launch_server --model-path Qwen/Qwen3-1.7B \
  --skip-tokenizer-init \
  --base-gpu-id 1 --port 30001

python test/srt/test_spec_verify_server_benchmark.py --mode edge \
  --num-clients 4 --num-draft-tokens 16 --max-tokens 256 \
  --server-url http://127.0.0.1:30000 \
  --draft-url http://127.0.0.1:30001
```

Server mode is one SGLang server with vanilla spec decoding:

```bash
python -m sglang.launch_server --model-path Qwen/Qwen3-8B \
  --speculative-algorithm STANDALONE \
  --speculative-draft-model-path Qwen/Qwen3-1.7B \
  --speculative-num-draft-tokens 16 \
  --speculative-num-steps 15 --speculative-eagle-topk 1 \
  --base-gpu-id 0 --port 30000

python test/srt/test_spec_verify_server_benchmark.py --mode server \
  --num-clients 4 --max-tokens 256
```

Metrics reported per round per edge:
- `TTFT` — `/spec_init` round-trip (edge) or first streamed token (server)
- `TPOT (e2e)` — total wall-clock per token
- `TPOT (server)` — verify-only time per token (edge mode only)
- `TPOT (draft)` — draft-only time per token (edge mode only)
- `Step (server fwd)` — raw verify forward duration per round
- `Step (draft gen)` — raw draft generation duration per round
- `Throughput` aggregate and per-client
- `Avg tok/step` — average tokens committed per round (= 1 + accepted)

### Running the mixed sweep

Same target server as the benchmark (with `--enable-spec-verify-server` + a spec algo — mixed mode is automatic), plus the draft server for edges:

```bash
python test/srt/test_spec_verify_server_mixed_sweep.py \
  --splits 4,0 3,1 2,2 1,3 0,4 \
  --num-draft-tokens 16 --max-tokens 256 \
  --server-url http://127.0.0.1:30000 \
  --draft-url  http://127.0.0.1:30001
```

For each `(n_server, n_edge)` pair, the script runs both client populations in parallel against the same target server and prints a table:

```
split   |  SERVER (/generate)                                  |  EDGE   (/spec_verify)                                |  agg
ns,ne   |  ok/N    TTFT m/p95 ms     TPOT m/p95 ms  tput/s     |  ok/N    TTFT m/p95 ms     TPOT m/p95 ms  tput/s     |  tput/s
 4,0    |  ...
 3,1    |  ...                                                  |  ...
 ...
```

What to look at:
- How does `/generate` TTFT/TPOT degrade as `n_edge` grows? (contention from verify forwards within the same tick)
- How does `/spec_verify` TTFT/TPOT degrade as `n_server` grows? (server batches steal GPU time from verify)
- Where is aggregate throughput maximized? Pure `/generate` (4,0) is the highest-throughput single-side baseline; if mixed splits beat it, the workloads complement each other.

Custom splits via `--splits`:
- Cross-product across totals: `--splits 1,0 0,1 2,0 1,1 0,2 4,0 2,2 0,4 8,0 4,4 0,8`
- Hold one side fixed, scan the other: `--splits 4,0 4,1 4,2 4,4 4,8`

## Performance characteristics

Empirical comparison on 1× node, 2× GPUs, target Qwen3-8B + draft Qwen3-1.7B, N=4 concurrent clients, K=15:

| Metric (median) | Edge mode | Server mode | Ratio |
|---|---|---|---|
| TPOT (e2e) | ~22 ms | ~6 ms | **~3.5×** |
| Throughput (aggregate) | ~230 tok/s | ~730 tok/s | ~3.2× |
| Avg tok/step | ~4.0 | ~5.0 | 0.8× |
| Step (server fwd) | ~19 ms | — | — |
| Step (draft gen) | ~44 ms | — | — |

**Where the gap goes:** the dominant cost is **per-decode scheduler ticks on the draft server**, not HTTP, not GPU contention, not the in-process Engine. A vanilla `/generate` with `max_new_tokens=K` runs as **K separate scheduler ticks** internally; vanilla spec decoding runs all K draft decodes in **one tick** as part of the spec-decode iteration. With K=15 that's ~14 extra dispatch cycles per round (~15-30 ms), which closely matches the observed gap.

This is **architectural overhead of the current implementation**, not a fundamental limit of the distributed-draft idea. Closing it would need either:
- A custom "draft-only" endpoint that runs K decodes per scheduler tick (mirrors the verify-only-server work, similar effort)
- Pipelining draft and verify across rounds so the K-tick cost overlaps with the verify forward
- Recognizing that in real deployments the alternative isn't "co-located spec decoding" — it's "no spec decoding on server" (because the server is offering verification-as-a-service to many edges that *can't* fit the target). Against that baseline, edge mode wins.

**Things that did NOT help:**
- Switching from in-process `sgl.Engine` to a separate SGLang draft server (~no change)
- HTTP keep-alive via `requests.Session()` (~no change)
- Per-edge trajectories vs shared-draft simulation (fixes correctness, not throughput)

**Things that did help:**
- `--skip-tokenizer-init` on the draft server (saves a few ms)
- Putting draft on its own GPU (eliminates target-vs-draft memory contention; modest)

**Variance / non-determinism note:** server batch size affects FP reduction order in CUDA, which can flip `argmax` in close calls and shift `Avg tok/step` slightly across runs. For accept-rate measurements use `--enable-deterministic-inference` on the server (slower but stable).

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
| `pool memory leak detected!` from `on_idle` while held reqs exist | Pool accounting expects every slot in `{available, evictable, protected, session_held, uncached}`; spec-host reqs don't appear in any of those | We deliberately skip `on_idle` in `event_loop_spec_verify_server`. Real fix would require integrating held-req lifecycle with the radix cache (call `cache_finished_req`-style release when freeing). |
| `available + evictable > total` after `/spec_finish` | `_free_held` returns slots to the allocator but doesn't notify the radix cache, which still tracks them as evictable → double-counted | Same workaround as above; same proper fix needed |

## Known PoC limitations

These are in scope for follow-up work; this skill should be updated when they're addressed.

### Performance-related

- **K-decode-as-K-ticks penalty on the draft side** (the dominant cost — see "Performance characteristics" above). A vanilla `/generate` runs each decode as its own scheduler tick; spec decoding runs all K decodes per round in one tick. Closing this needs a custom "draft-only" endpoint with its own tight-loop scheduler — comparable effort to the verify-only-server work.
- **Sequential draft → verify, no pipelining.** Each round waits for verify before starting the next draft. Pipelining round R+1's draft against round R's verify would roughly halve the per-round latency. Not implemented.
- **Greedy acceptance only.** Full rejection sampling needs the edge to ship draft probabilities (`SpecVerifyReqInput.draft_distributions` field exists but is unused). The acceptance kernel needs to be replaced with one that takes `(target_logits, draft_distributions, draft_token_ids)`.
- **DFlash verify only.** Verify-server uses `DFlashVerifyInput` (flat block, custom_mask). Adding STANDALONE/EAGLE-chain support (so both modes use the same verify kernel) is non-trivial — it requires building `EagleVerifyInput` with correctly-shaped `retrieve_*` tree-traversal indices for a degenerate single-chain. Empirically, expected impact is small (~5-10% TPOT) given the K-tick draft cost dominates.

### Operational

- **`--speculative-algorithm DFLASH` is required** to load the attention backend's TARGET_VERIFY paths. The actual DFlash draft model is wasted memory. Removing this would require initializing the spec attention backend without instantiating `DraftWorkerClass`.
- **No idle-timeout / KV GC.** Disconnected edges leak KV until `/spec_finish` is called.
- **One outstanding op per rid.** Concurrent `/spec_verify` calls on the same rid in `tokenizer_control_mixin._spec_send_and_wait` will clobber each other's future. Document or enforce.
- **Single-tokenizer assumption.** `/spec_init` accepts `text` only when `tokenizer_manager.tokenizer is not None`. With `--skip-tokenizer-init`, callers must send `input_ids`.
- **No support for batched `/spec_init`** in [SpecVerifyServer._run_init_batch](../../../python/sglang/srt/spec_verify_server.py) — inits are processed one at a time. For high-concurrency edge spin-up this should be a single batched prefill.
- **EAGLE-style drafting on the edge needs hidden-state return.** If you ever want the edge to run EAGLE rather than a plain LM, `/spec_verify` would need to ship the last-token hidden state back, mirroring what `disagg_prefill` does (see [disaggregation/prefill.py:530](../../../python/sglang/srt/disaggregation/prefill.py#L530)).

## Investigation history (lessons learned)

Things that **looked** promising but turned out to make little or no difference:

- Switching the local draft from in-process `sgl.Engine` to a separate SGLang draft server (~no change). Suggested per-call dispatch overhead was actually scheduler-tick overhead inside the engine itself.
- HTTP keep-alive via `requests.Session()` (~no change; localhost RTT is sub-ms).
- Per-edge trajectories vs shared-draft simulation (fixed correctness — accept rates were diverging across edges due to FP non-determinism with N>1 — but didn't change throughput).

The investigation took several iterations of "find the bottleneck → fix it → measure → still gap → next bottleneck." The final identified cost (K decode ticks per round on the draft side) is **architectural** — it's the price of using a generation API for what spec decoding does in one scheduler iteration. This is documented in "Performance characteristics" so future investigators can skip the initial dead-ends.

## Where to read for context

- DFlash flat verify primitive: [python/sglang/srt/speculative/dflash_info.py:148](../../../python/sglang/srt/speculative/dflash_info.py#L148) (`DFlashVerifyInput`)
- Attention backend dispatch reading `seq_lens` for verify: [python/sglang/srt/layers/attention/flashinfer_backend.py:1273](../../../python/sglang/srt/layers/attention/flashinfer_backend.py#L1273)
- Mask policy resolver: [python/sglang/srt/speculative/dflash_utils.py:92](../../../python/sglang/srt/speculative/dflash_utils.py#L92) (`resolve_dflash_verify_mask_policy`)
- Reference for how PD-disaggregation ships hidden state from prefill→decode (relevant if extending to EAGLE-style edges): [python/sglang/srt/disaggregation/prefill.py:530](../../../python/sglang/srt/disaggregation/prefill.py#L530)
