# Mistral 5 Flash on SM90: prefill experiments

Status: 31 December 2026. Experimental, not proposed for `main`.

Setup: Mistral 5 Flash, BF16, one 8×H200 host, two TP4 replicas. MTP with 3 draft tokens, chunked prefill, 8192 batched tokens, 64 sequences, HiSparse host pool plus Mooncake Store. One replica takes the changes, the other stays on the old code as the reference.

## Problem

Steps with prefill were slow almost regardless of their size. Above 512 positions a step ran without CUDA graphs: about 3500 separate launches, 205–310 ms of host time for about 145 ms of GPU work. Ranks then waited for the slowest host thread in all-reduce. The exchange itself takes about 14 ms per step.

Nearly half of the launches came from the recurrent GDP layers. cuDNN's one-call prefill needs SM100, so SM90 fell back to a chain of about 41 launches per layer.

## Changes

| Step | Change | In this branch |
|---|---|---|
| P7 | GDP prefill in FlashInfer's Cake kernel on SM90, `VLLM_M5_GDP_PREFILL_SM90=1`, off by default | yes |
| P7c | Prefill CUDA graphs up to 8192 tokens, configuration only | below |
| P8 | HiSparse staging copies rows as 16- or 8-byte words instead of single bytes | yes |
| P9 | Sharded top-k in the sparse indexer stays on under prefill graphs | no, it depends on a sharded indexer that `main` does not have |

P7c is this argument:

```bash
--compilation-config '{"prefill_cudagraph_capture_token_sizes":[1,2,4,8,16,24,32,40,48,56,64,80,96,112,128,160,192,224,256,320,384,448,512,640,768,896,1024,1280,1536,1792,2048,2080,2112,2176,2304,2560,3072,3584,4096,4160,4224,4352,4608,5120,6144,7168,8192]}'
```

The branch also holds two fixes found on the way: Mooncake save pins are qualified by physical block pool, and indexer block size declarations are validated before selection.

## Results

Measured on a stack based on `1962218ab` with further local patches, not on this branch. Synthetic load, same tokens and schedule in each run, replica out of routing.

| Prefill graphs (P7c), two runs each | Before | After |
|---|---:|---:|
| Decode, tok/s | 1684 / 1757 | 1858 / 1859 |
| Prefill, tok/s | 19,781 / 19,144 | 21,800 / 21,885 |
| Mixed load, TTFT p50, ms | 336 / 343 | 247 / 243 |
| Mixed load, p99 gap between chunks, ms | 213 / 251 | 98 / 116 |
| Host time of a large step, traced, ms | 205–223 | 61–90 |
| Graph memory / KV cache, GiB | 3.15 / 55.1 | 5.37 / 52.9 |

- **P7:** launches in GDP layers fell from 1653 to 284 per step, and host time in them from 100 to 50 ms under the profiler. The two traces had different traffic.
- **P8:** one copy of 235 MB fell from 1.36 to 0.16 ms. The effect on throughput and TTFT was within noise.
- **P9:** first read of six 100k-token dialogues fell from 27.2 to 25.4 s, and TTFT p50 of their continuations from about 330 to 298 ms.
- **Memory with P7–P9:** no errors under 60 concurrent requests, 400k-token dialogues and one 850k-token dialogue. At least 6.4 GiB per GPU stayed free. An earlier drop to 417 MiB on one GPU was not reproduced.

## Correctness

- **P7, mode `1`:** 23 of 23 tests against FLA and a float64 recurrence passed on H200. Results match within rounding, not bit for bit.
- **P7, mode `fla`:** meant to be bit-exact, but 12 of 24 cases differ by 2e-6 to 3e-5 on long batches. Those tests are left failing.
- **P8:** 144 combinations of layouts matched byte for byte.
- **Answers:** compared on 8 prompts only. New and old versions differ about as often as a version differs from itself.

## Not verified

- **P7 and P8 on this base.** They were ported from `1962218ab` and have only been linted and compiled here. On `main`, `-exp(A_log)` is computed per call. The measured stack cached it.
- Quality on a larger prompt set.
- Any GPU other than H200.

## Next

1. Compare answers on a larger set, then decide whether the reference replica moves to the new code.
2. Run `tests/models/mistral/test_gdp_prefill_sm90.py` on this branch on SM90.
3. Launch the GDP kernel directly and merge its input preparation: an estimated 8–13 ms of host time per step.
4. Study the wide residual norm and all-reduce, which now matter more because large steps are GPU-bound.
5. Warm up the first large prefill after a start. One waited 13 s, cause unknown.

## Method

- Change one factor at a time and keep the other replica as the reference.
- Judge GPU load by power and tokens per joule. GPU utilization stays high while small kernels run.
- Take energy from the NVML counter. Instantaneous power sampled once a second was too noisy.
- `nsys profile ... sleep` records hardware counters but no CUDA kernels of a running server. Kernel traces came from vLLM's Torch profiler.
- Give every run its own `cache_salt`, or the prefix cache hides the prefill cost.
