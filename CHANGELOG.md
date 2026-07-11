# Changelog

## v0.3.0

A code review pass fixed a set of bugs and robustness issues across the model,
training, and interface layers. Entries are grouped by area. Each entry says
what changed and why.

### Chat and generation

- Fixed a crash when the sampling temperature was set to 0. `/temp 0` used to
  divide the logits by zero, produce NaNs, and take down the whole chat screen.
  Temperature of 0 or less now generates greedily (picks the most likely token).
  The `/temp` command also rejects values of 0 or below with a friendly message.

- Fixed a crash when top-k was larger than the vocabulary. `/topk 99999` used to
  raise an out-of-range error and take down the chat screen. Top-k is now clamped
  to the vocabulary size, and the `/topk` command rejects negative values.

- Added bounds checks to the other chat commands. `/loops` and `/tokens` now
  require a value of at least 1 instead of silently accepting 0 or negative
  numbers that would misbehave deeper in the model.

- Generation now stops when the model emits the end-of-text token instead of
  always running the full token budget. Replies used to ramble past their
  natural end and print junk. The stop token is passed through from chat,
  pretraining samples, and SFT samples.

- Pressing Ctrl-C while the model is generating now cancels that reply and
  returns to the prompt instead of exiting the whole app.

- Loading a checkpoint in chat now handles any load error, not just a missing
  file. A corrupt or mismatched checkpoint used to crash the interface; it now
  reports the problem and returns to the menu.

### Training data and loops

- Fixed the SFT data builder dropping the stop token on long answers. When a
  response was longer than the length budget, truncation cut off the end-of-text
  marker, so the model was trained to never stop. Truncation now keeps the
  marker. This is the training-side half of the "generates forever" problem.

- Added a clear error when a dataset is too small to sample a training window,
  instead of a confusing crash from the random sampler.

- Added a guard that the tokenizer vocabulary fits in the 16-bit token files
  used for pretraining data. A larger tokenizer would have silently corrupted
  the stored token ids; now it fails early with a clear message.

- Pretraining no longer applies weight decay to 1-D parameters (layer norm gains
  and biases). Decaying those is not standard and can slightly hurt training.
  Only weight matrices are decayed now. This affects new pretraining runs only.

- SFT now checks that its sequence length is at least the data preparation
  length at startup. A smaller value could truncate away the whole response and
  produce an empty, NaN-prone training batch.

### Model architecture

- Fixed the adaptive halting weights not summing to 1 for tokens that never
  reach the halt threshold within the loop budget. Those tokens had their hidden
  state silently shrunk before the output head. The leftover weight is now
  assigned to the final step so every token is weighted correctly.
  Note: this changes the forward pass for already-trained checkpoints (only for
  tokens that never halt), so their output may shift slightly.

- Made the mixture-of-experts load balancing actually work. The router had a
  balancing bias that was created but never updated, so experts could collapse
  onto a few while the rest went unused. The bias is now nudged toward
  under-used experts during training. It does nothing at inference, so loading
  existing checkpoints is unaffected.

- Zero-initialised the recurrent LoRA adapter's up-projection so the adapter
  starts as a no-op, as LoRA is meant to. It previously injected random noise
  into the recurrent state from the first step. This affects new training only;
  existing checkpoints restore their trained values.

- RMSNorm now computes its normalisation statistic in float32 and casts back.
  Computing it in bf16 or fp16 loses precision. This slightly changes the
  forward pass for existing checkpoints but improves stability.

### Checkpoints and loading

- Checkpoints now load with PyTorch's safe loading mode instead of unpickling
  arbitrary data. Loading an untrusted checkpoint could previously run arbitrary
  code. The model config is the only non-tensor payload and is explicitly
  allow-listed. Verified that existing checkpoints still load, including on
  resume with optimizer state.

- Fixed checkpoint pruning so it always keeps at least the checkpoint just
  written. A keep count of 0 previously kept everything or, with the naive fix,
  would have deleted the current file.

### Configuration and validation

- The model config now validates itself when built: it checks that dimensions
  divide evenly by head counts, that the expert routing counts make sense, and
  that head dimensions are even for rotary embeddings. This turns confusing deep
  shape errors into clear messages. Loading a checkpoint skips this check, so old
  checkpoints are unaffected.

- The tokenizer now reports its vocabulary size including any added special
  tokens, so the model embedding is sized correctly for tokenizers other than
  the default. No change for the default GPT-2 tokenizer.

- Building a model now keeps the larger of the variant's advertised context
  length and the configured sequence length, rather than silently discarding the
  variant value.

### Interface housekeeping

- The main menu and resume screens no longer crash if a stray file named like a
  checkpoint but without a numeric step is present. Such files are skipped.

- Size lists in the menu and resume screens are now ordered smallest to largest
  by the variant registry instead of alphabetically, so 7m comes before 100m.

### Not changed on purpose

- The shared-expert width and the largest variant's LoRA rank were left as-is.
  Changing them would break loading existing checkpoints or depends on intended
  values only the author knows.

- SFT gradient accumulation weighting and saving the random-number state into
  checkpoints were left for later. The first is inactive at the default settings;
  the second conflicts with the safe checkpoint loading change above.
