# Run an experiment (generic procedure)

The project's skill gave you its data, its representations/architectures and its design defaults.
This is the part that is the same for every project using `mlcore.runs`.

All limits (cost per request, instances, cells, 24 h spend) are enforced **in code** by the project's
`scripts/exp/launch.py`. Never try to work around a refusal; you only translate the user's sentence into a
request file and call the launcher.

## Steps
1. Install the project and pin wandb as its skill says (idempotent). A wrong wandb version makes the cloud
   proxy block authentication ("Failed to verify credentials ...").
2. Write `config/requests/<experiment>.yaml` from what the user asked, following the project's rules.
   `experiment` is a NEW lowercase slug (it becomes the W&B group); re-using a name only re-runs unfinished
   cells. Prefer an existing example request as a template.
3. `python scripts/exp/launch.py config/requests/<experiment>.yaml --plan`; show the user the output (cells,
   estimated GPU-hours and cost). Exit 2 = invalid request: fix the file and retry. Exit 1 = refused by a cap:
   report it, do not retry with different caps.
4. Only if the user asked to run it (not just to plan), run the same command with `--go`. Relay what it
   printed verbatim, including a refusal. Never edit `config/runs/*.yaml`, never call `vastai` to create
   instances yourself.
5. Tell the user where results appear (W&B project and group) and that the hourly watcher analyses the
   experiment when every cell has finished.

## Notes
- `--go` re-checks the caps against live instances and the 24 h spend ledger, and launches only cells without a
  finished W&B run, so repeating a request is safe.
- Re-launch the unfinished cells of an experiment (the watcher prints `RETRY <experiment>`):
  `python scripts/exp/launch.py --retry <experiment>`.
- Read-only status of everything running: `python scripts/exp/watch.py --dry-run`.
- If the project's data changed, the user re-publishes the data artifact on the laptop before a launch.
