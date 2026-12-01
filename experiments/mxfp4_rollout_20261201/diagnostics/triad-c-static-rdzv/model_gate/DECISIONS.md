# Gate decisions made while the user is AFK

- The gate has no default model path. An earlier canary used the public
  `Qwen/Qwen3-8B` cache snapshot, and its report explicitly says it is not
  established as the historical FINAL `Qwen3-8B-Base` asset. The correct
  choice is to require an explicit `--model` plus an outer mount receipt for
  `$S/data/models/Qwen3-8B-Base`; matching `config.json` bytes alone do not
  distinguish model sources.
- The model source receipt must bind the outer host source, exact container
  target, pinned image, read-only status, and config hash. The gate will not
  run until the parent runner verifies the actual mount and provides that
  record. This resolves the host/container alias uncertainty without guessing
  or asking the AFK user.
- AITER source pins come from the existing image-7e runtime source manifest;
  the worker reports actual imported GEMM, config, common GEMM, weight-shuffle,
  and scale-shuffle module identities. An image/source mismatch is no-go.
- The FINAL base YAML and its generator are read from the existing native
  FINAL source root via a read-only bind and checked against the existing
  `cd9b31…` / `e28a1e…` source pins. The generated MXFP4 `train-config.yaml`
  has its own `422945…` pin and a different role, so it is not substituted for
  either generator input. The package carries no recipe copies; the harness
  still launches only the serving engine and records its actual ATOM `Config`.
- A disposable `--steps 1 --graph-max 1` output is generated inside the private
  run root; its serving kwargs use the hash-pinned target FINAL
  `overlay/lumenrl/trainer/rl_trainer.py` projection. The receipt includes all
  source `atom_cfg` / `vllm_cfg` serving fields and explicit B1, one-step, and
  direct-engine deltas. No trainer module is imported or started.
- The gate observer goes before the frozen candidate import finder, then loads
  the canonical module through `PathFinder` and explicitly chains the frozen
  adapter before wrapping the model-load method. Python import finders stop at
  the first finder that returns a spec, so placing this observer behind the
  candidate finder would silently omit the worker receipt.
- ATOM `ReqGraph` capture is expected on the first public short request, not
  engine construction. A second identical short request explicitly proves
  public-request replay before refit, and a third proves replay after refit.
  The first request's two output tokens alone would not prove replay if the
  graph is first captured on its one-token decode.
- The required prefill is accepted only when actual caller receipts show the
  exact M=32768 dispatch. A prompt request size by itself does not establish
  that the scheduler formed the candidate's admitted shape.
- This work prepares a correctness/integration diagnostic only. No remote
  command, container, GPU, performance test, or training step has run here.
