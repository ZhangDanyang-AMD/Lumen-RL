# Native MX logprob triad A/B diagnostic

The production hyperparameters and precision configuration remain unchanged.
One real cached training prompt, native MXFP4 and BF16 lm_head, natural EOS with
a diagnostic cap of 256 tokens. A and B use the same public serving driver.
Resources retain shared lock, fresh unskipped eight-GPU KFD and aggregate idle,
exact owned-container cleanup and a read-only source/checkpoint container.
Private raw tokens/logits stay in each mode-0700 run directory on rack65.
This is numerical diagnosis, not FINAL throughput or training acceptance.
