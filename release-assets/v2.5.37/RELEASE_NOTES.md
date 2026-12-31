# ASR Workflow Unified V2.5.37 Lite — Cohere model_limit Deep Recovery

## Root cause addressed

A real Windows run returned speech.cpp exit code 3 (`stop=model_limit`) for a 26.939-second leaf interval. V2.5.36 used a shared 28-second minimum retry floor, so it stopped without attempting smaller slices even though the interval was still too long for Cohere's output-token ceiling.

## Changes

- Separate recovery floors by failure type: `model_limit` continues down to 8 seconds; `untimed` keeps the conservative 28-second floor.
- Keep the existing 1-second overlap and recursive midpoint split; only incomplete intervals are resubmitted.
- Increase recursion safety depth to 10 and impose a total 512-attempt safety budget.
- Record per-attempt minimum lengths, depth and attempt budget in the Cohere adaptive log / merged JSON.
- Preserve the existing Cohere pipeline cache identity: a successful old SRT/JSON pair was only written after every interval completed, so it remains valid and can be reused. A failed 26.939-second run has no valid output pair and will automatically be retried with the new 8-second model-limit floor.
- Preserve complete-only merge policy: parent partial output never enters the final transcript; all child intervals must return complete timestamped segments before QA/PLaMo can start.

## Preserved

- Default English/Korean speech.cpp Cohere backend and all configured model paths.
- Japanese Haas-ja-v1.5 / speech.cpp path.
- Explicit CrispASR backend and all existing CrispASR GGUF paths.
- Batch queue, serial execution, one-time preflight, checkpointing, translation, QA, subtitle and MKV pipeline.

## Regression validation

- Adds a reproduction test for a 26.939-second clip that returns exit=3 whenever a child is longer than 8 seconds. The adapter must split below the old 28-second floor, complete all child calls, and merge only complete timestamped results.
- Existing 180-test regression suite retained, plus the new model-limit regression.

## Configuration upgrade behavior

- Example config schema version is advanced to 2.5.37.
- The additive config merger preserves existing model paths, backend selections, glossary settings and subtitle style; the pre-upgrade backup uses `ASR_config_before_v2_5_37.json`.
