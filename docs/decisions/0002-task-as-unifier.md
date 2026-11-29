# 0002. `Task` unifies discriminative and generative training

Date: 2026-11-28. Status: accepted (provisional until a real GAN/diffusion project uses it).

## Context
soamp's `Trainer` assumed one batch signature `(peptide, organism, label)` and a single
logit. Future generative work (GANs with alternating optimisers, diffusion with sampled
timesteps, autoregressive LMs) cannot be expressed as "forward, loss, backward". Two
separate training loops would drift, which is the failure the project guideline warns about.

## Decision
`Trainer` only calls `task.step(batch)`, `task.eval_step(batch)` and the state methods.
What a step *is* belongs to the `Task`. Sampling is a separate capability (`Sampler`
protocol), not a base class, so a classifier does not pretend to sample.

## Evidence
`tests/acceptance/test_one_trainer_four_tasks.py` runs a pure-Python classifier, a torch
classifier, an sklearn classifier and a torch VAE through one unchanged `Trainer`,
`Checkpointer` and `Evaluator`.

## Consequences
- GAN/diffusion tasks are written entirely inside `Task`; the loop is not touched.
- Batches are `Any`, so type checking cannot catch a batch/task mismatch. The tests per
  task carry that burden.
- The VAE is the only generative case exercised so far. A real GAN (two optimisers) or
  diffusion model may expose a gap; if it requires changing `Trainer`, revisit this ADR.
