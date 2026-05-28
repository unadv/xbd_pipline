#!/usr/bin/env bash

# Shared artifact/data layout resolver.
# Requires PROJECT_ROOT to be set before sourcing.

if [[ -z "${PROJECT_ROOT:-}" ]]; then
  echo "PROJECT_ROOT is required before sourcing common/sh/layout.sh" >&2
  return 1 2>/dev/null || exit 1
fi

layout_trim() {
  local x="$1"
  x="${x#${x%%[![:space:]]*}}"
  x="${x%${x##*[![:space:]]}}"
  printf '%s' "$x"
}

layout_init() {
  RUN_GROUP="${RUN_GROUP:-default}"
  DATA_VARIANT="${DATA_VARIANT:-full}"
  ARTIFACT_ROOTS="${ARTIFACT_ROOTS:-output=output,results=results,logs=logs,data_store=data_store}"

  ART_ROOT_OUTPUT="output"
  ART_ROOT_RESULTS="results"
  ART_ROOT_LOGS="logs"
  ART_ROOT_DATA_STORE="data_store"

  local token key value
  IFS=',' read -r -a _layout_kvs <<< "$ARTIFACT_ROOTS"
  for token in "${_layout_kvs[@]}"; do
    token="$(layout_trim "$token")"
    [[ -z "$token" ]] && continue
    key="$(layout_trim "${token%%=*}")"
    value="$(layout_trim "${token#*=}")"
    [[ -z "$key" || -z "$value" ]] && continue
    case "$key" in
      output) ART_ROOT_OUTPUT="$value" ;;
      results) ART_ROOT_RESULTS="$value" ;;
      logs) ART_ROOT_LOGS="$value" ;;
      data_store) ART_ROOT_DATA_STORE="$value" ;;
    esac
  done
}

layout_output_stage_dir() {
  local stage="$1"
  printf '%s' "$PROJECT_ROOT/$ART_ROOT_OUTPUT/$stage/$RUN_GROUP"
}

layout_results_stage_dir() {
  local stage="$1"
  printf '%s' "$PROJECT_ROOT/$ART_ROOT_RESULTS/$stage/$RUN_GROUP"
}

layout_logs_stage_dir() {
  local stage="$1"
  printf '%s' "$PROJECT_ROOT/$ART_ROOT_LOGS/$stage/$RUN_GROUP"
}

layout_output_exp_dir() {
  local stage="$1"
  local exp_id="$2"
  printf '%s' "$(layout_output_stage_dir "$stage")/$exp_id"
}

layout_results_exp_dir() {
  local stage="$1"
  local exp_id="$2"
  printf '%s' "$(layout_results_stage_dir "$stage")/$exp_id"
}

layout_data_stage_dir() {
  local stage="$1"
  local variant="${2:-$DATA_VARIANT}"

  local canonical="$PROJECT_ROOT/$ART_ROOT_DATA_STORE/$variant/$stage"
  if [[ -d "$canonical" ]]; then
    printf '%s' "$canonical"
    return
  fi

  local legacy_variant="$PROJECT_ROOT/data_store_${variant}/$stage"
  if [[ -d "$legacy_variant" ]]; then
    printf '%s' "$legacy_variant"
    return
  fi

  local legacy_flat="$PROJECT_ROOT/data_store/$stage"
  if [[ -d "$legacy_flat" ]]; then
    printf '%s' "$legacy_flat"
    return
  fi

  printf '%s' "$canonical"
}
