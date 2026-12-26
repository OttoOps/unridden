# Replay the fixed Glance Name model on verified phrase states

Proposed, 2026-12-26

## Context

The Name question supplies two to eight numbered alternatives and one abstention. The caller needs a useful phrase or an empty result. The active ranker always picks a phrase, even when none is worth displaying. A second model estimates the probability that showing this choice is correct, is a swap, or should have been an abstention.

[ADR 0039](0039-phrase-replay.md) removes visible identifiers. This trained head needs the numbered options in their original order, plus hidden states. [ADR 0040](0040-report-reader-replay.md) uses a fixed label set and one final state. Scoring Name also requires a state at the end of every active option.

## Decision

Keep the trained model in a local JSON file under an independent digest. Include only the parameters for the selected ranker, abstention predictor and display model. Bind the file to the model, runtime, capture binary and fit. Require a separate trusted per-record digest, prompt digest and token count. Reject reordered token labels, invalid offsets, reused contexts and incomplete records.

Use the length in Unicode scalars and words, logits and normalized contrasts with competitors to score phrases. Use the native prediction, rank distribution, abstention predictor and position information for display. For an active winner after the first, add 0.45 to the priority of twice the correct probability minus the unclear probability. Display only above 1.3853509161249085. These two values come from the training folds. Keep them separate from the three outcome probabilities.

The record carries lengths and states. The caller retains the ordered phrase mapping and input text. The head returns an active key such as `c2` and a separate optional display key. An empty display always means abstain. The study can sort the returned priorities when comparing policies at a fixed display count.

## Consequences

This replay needs no live model or network. The hidden states remain sensitive. The trusted manifest is responsible for pairing them with the original rubric and phrase order. A record cannot establish its own provenance.

Cross-language tests use 28 deterministic synthetic records at all seven widths. They cover correct, swap and unclear probabilities, active distributions, priorities and display choices. Parity alone says nothing about the quality of a predicted name.

The replay lives in the research module. No service or request handler calls it. A live benchmark still follows [ADR 0029](0029-inference-threads-and-benchmark-consent.md).
