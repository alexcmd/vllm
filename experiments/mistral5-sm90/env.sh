#!/usr/bin/env bash
# Unified runtime configuration for Wave-2 overlays on nightly-1962218ab.

# P1: SM90 GDP recurrence + fused gdn_decode_prep
: "${VLLM_M5_DISABLE_SM90_GDP:=0}"
export VLLM_M5_DISABLE_SM90_GDP

# P2: 2-Chunk Folded ShardQ + compact Q projection + private nosave lookup skip
: "${VLLM_SPARSE_INDEXER_MAX_LOGITS_MB:=1024}"
: "${M5_DISABLE_SHARDQ:=0}"
: "${M5_SHARDQ_PROJECT_Q:=1}"
: "${VLLM_M5_DISABLE_PRIVATE_NOSAVE_SKIP:=0}"
export VLLM_SPARSE_INDEXER_MAX_LOGITS_MB M5_DISABLE_SHARDQ M5_SHARDQ_PROJECT_Q VLLM_M5_DISABLE_PRIVATE_NOSAVE_SKIP

# P3 / P9: Exact TP4 draft Top-1 + rank-aware Eagle RMSNorm + fixed ShardQ-compatible MTP Q-last
: "${VLLM_M5_HISPARSE_RESIDENT_FASTPATH:=0}"
: "${VLLM_M5_HISPARSE_RESIDENT_MAX_REQS:=16}"
: "${VLLM_M5_HISPARSE_RESIDENT_KERNEL:=auto}"
: "${VLLM_M5_HISPARSE_RESIDENT_RESET_HOT:=1}"
: "${VLLM_M5_MTP_TOP1:=1}"
: "${VLLM_M5_MTP_PREFILL_QLAST:=1}"
: "${VLLM_M5_MTP_RANK_NORM:=1}"
: "${VLLM_M5_MTP_PREFILL_QLAST_MIN_TOKENS:=256}"
export VLLM_M5_HISPARSE_RESIDENT_FASTPATH VLLM_M5_HISPARSE_RESIDENT_MAX_REQS
export VLLM_M5_HISPARSE_RESIDENT_KERNEL VLLM_M5_HISPARSE_RESIDENT_RESET_HOT
export VLLM_M5_MTP_TOP1 VLLM_M5_MTP_PREFILL_QLAST VLLM_M5_MTP_RANK_NORM VLLM_M5_MTP_PREFILL_QLAST_MIN_TOKENS

case "$(printf %s "${VLLM_M5_MTP_TOP1}" | tr '[:upper:]' '[:lower:]')" in
  0|false|no|off|"")
    SPEC_CFG='{"method":"mtp","num_speculative_tokens":3}'
    ;;
  *)
    SPEC_CFG='{"method":"mtp","num_speculative_tokens":3,"use_local_argmax_reduction":true}'
    ;;
esac

# P4: Fused MoE AR (M<=585) + Adaptive Humming + Batch-Sharded Sampling
: "${VLLM_M5_FUSED_MOE_AR:=1}"
: "${VLLM_M5_MOE_OVERLAP:=off}"
: "${VLLM_M5_MOE_OVERLAP_MAX_TOKENS:=1024}"
: "${VLLM_M5_HUMMING_ADAPTIVE:=1}"
: "${VLLM_M5_HUMMING_GROUPED_MIN_TOKENS:=257}"
: "${VLLM_M5_HUMMING_MAX_WORKSPACE_MIB:=600}"
: "${VLLM_M5_SHARDED_UP_PROJ:=0}"
: "${VLLM_M5_BATCH_SHARDED_SAMPLING:=1}"
export VLLM_M5_FUSED_MOE_AR VLLM_M5_MOE_OVERLAP VLLM_M5_MOE_OVERLAP_MAX_TOKENS
export VLLM_M5_HUMMING_ADAPTIVE VLLM_M5_HUMMING_GROUPED_MIN_TOKENS VLLM_M5_HUMMING_MAX_WORKSPACE_MIB
export VLLM_M5_SHARDED_UP_PROJ VLLM_M5_BATCH_SHARDED_SAMPLING

if [[ "${VLLM_M5_BATCH_SHARDED_SAMPLING}" == "1" ]]; then
  if declare -p EXTRA_ARGS >/dev/null 2>&1; then
    _has_bss=0
    for _arg in "${EXTRA_ARGS[@]}"; do
      if [[ "${_arg}" == "--enable-batch-sharded-sampling" ]]; then
        _has_bss=1
        break
      fi
    done
    if [[ "${_has_bss}" == "0" ]]; then
      EXTRA_ARGS+=(--enable-batch-sharded-sampling)
    fi
    unset _has_bss _arg
  else
    EXTRA_ARGS=(--enable-batch-sharded-sampling)
  fi
fi

# P5: SM90a 2D-split 8-head FP8 MQA logits kernel
: "${VLLM_M5_INDEXER_H8:=1}"
export VLLM_M5_INDEXER_H8

# P7: Dynamic step prefill token budget when active decodes exist
: "${VLLM_M5_DECODE_PREFILL_BUDGET:=0}"
: "${VLLM_M5_PROTECT_RUNNING_DECODES:=1}"
export VLLM_M5_DECODE_PREFILL_BUDGET VLLM_M5_PROTECT_RUNNING_DECODES

# P8: Small-batch replicated bypass for Batch-Sharded Sampling + draft_tokens reuse
: "${VLLM_M5_BSS_MIN_REQS:=4}"
: "${VLLM_M5_BSS_MIN_LOGITS:=16}"
: "${VLLM_M5_DRAFT_TOKENS_REUSE:=1}"
: "${VLLM_M5_BSS_BYPASS_VERIFY:=0}"
export VLLM_M5_BSS_MIN_REQS VLLM_M5_BSS_MIN_LOGITS VLLM_M5_DRAFT_TOKENS_REUSE VLLM_M5_BSS_BYPASS_VERIFY

# P10: Private per-request GPU suffix hybrid over MTP3
: "${VLLM_M5_GPU_SUFFIX:=0}"
: "${VLLM_M5_SUFFIX_WINDOW:=32768}"
: "${VLLM_M5_SUFFIX_MIN_MATCH:=10}"
: "${VLLM_M5_SUFFIX_CONFIRM_MATCH:=6}"
: "${VLLM_M5_SUFFIX_LOG_EVERY:=0}"
export VLLM_M5_GPU_SUFFIX VLLM_M5_SUFFIX_WINDOW VLLM_M5_SUFFIX_MIN_MATCH VLLM_M5_SUFFIX_CONFIRM_MATCH VLLM_M5_SUFFIX_LOG_EVERY
