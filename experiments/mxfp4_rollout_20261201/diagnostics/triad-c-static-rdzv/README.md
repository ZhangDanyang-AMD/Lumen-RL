# MXFP4 triad C: no-update actor endpoint

This local-only runner reuses Rack65 lock, aggregate idle, fresh KFD, exact
container verification and cleanup. It copies the existing A schedule verbatim
into a new private run directory. The model, FINAL3 config, Lumen runtime and
helper remain read-only. One torchrun rank calls compute_log_probs; no optimizer
step or training call is permitted. Only a bounded status receipt is public;
tokens and per-token logprobs remain private on the target host.

CLI: `bash run_rack65_model_gate.sh TAG GENERATION_TAG`.
This is a numerical diagnostic, not an RL throughput or quality acceptance run.
The copied private schedule keeps its original /cbp/private container identity.
Local contract checks do not establish successful actor/GPU execution.

## C-arm rendezvous decision

The prior `--standalone` launch in a `--network none` container selected the
container hostname for rendezvous. The observed hostname did not resolve, so
the worker waited for the rendezvous timeout before the actor ran. This copy
uses static rendezvous at `127.0.0.1:29500` with one node, rank zero, and one
process. Loopback avoids DNS in the container's private network namespace;
the fixed port is isolated to that namespace. The generated expectation and
actual Docker command use the same arguments.

The original runner and prior failed-run evidence are preserved. CPU tests
check the actual command and its expectation, while payload hashes are
regenerated and verified. No real torchrun, model, or GPU launch was run, so
this change does not establish runtime success.
