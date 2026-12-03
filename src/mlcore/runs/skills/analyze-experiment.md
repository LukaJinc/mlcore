# Analyze an experiment (generic procedure)

The project's skill gave you its specifics. Run `python -m mlcore.runs.definition` first: it prints what this
project measures (selection metrics, checks with their thresholds, breakdowns) - that definition, not your own
judgement, decides what counts as a result or a warning. Scripts compute every number, chart and the PDF; you
write only the interpretation, from `facts.json` alone.

## On demand ("how did X do?", "compare X and Y")
1. Install the project and pin wandb as its skill says.
2. `python scripts/exp/analyze.py --experiment <group> [--experiment <group2> ...] [--baseline-run <run name>]`
   (without `--baseline-run` the best run is the baseline). The last line printed is the directory `D`.
3. Read `D/facts.json` and write `D/narrative.json`:
   ```json
   {"title": "<=80 chars", "summary": ["<=3 bullets"],
    "slides": [{"title": "...", "bullets": ["<=3"], "figure": "ranking|fit_vs_val|curves|<breakdown name>|null"}],
    "next_experiments": [{"title": "...", "rationale": "...", "request": { <a full, valid request> }}]}
   ```
   Hard rules (the validator rejects violations and says where):
   - Every number must exist in facts.json (any rounding). Do not compute new numbers; at most 6 slides, 3 bullets each.
   - Select with the definition's selection metrics only; other metrics are context.
   - A `tie` verdict is a tie; never declare a winner inside fold noise. Mention every `warn` flag that matters
     and the single-seed caveat.
   - Cover **every breakdown** the definition declares (`facts.breakdowns`): best run per value, weakest value,
     values where the overall best run is not the best, breakdown flags. Say when a conclusion rests on the pooled
     numbers only.
   - Recommendations come from the same folds as the ranking: say they must be confirmed on the held-out test split
     before being believed, and never touch the test split yourself.
   - Each `next_experiments[].request` is a valid, NEW-named request (<=3), cheap enough for the caps, aimed at the
     biggest uncertainty in the facts.
4. `python scripts/exp/build_deck.py --dir D`
   - `NARRATIVE REJECTED`: fix narrative.json as listed and re-run (up to 3 times).
   - `UNCHANGED`: this exact input was already published; give the user the existing report (W&B artifact
     `exp_report-<experiment>` in the ops project) and stop.
   - `PUBLISHED <artifact>`: D now has `deck_spec.json`, `deck.pdf`, `figures/*.png`.
5. Create the deck as a **Claude Slides artifact** for the phone: Artifact tool, `action: "quickstart"`,
   `intent: "slides"`, then follow its instructions (`auto_open: "after_first_write"`). Titles and bullets come
   **verbatim from `D/deck_spec.json`**, one slide per entry in order; for entries with a `figure`, use
   `D/figures/<figure>`. Add nothing, change no number.
6. `PushNotification` with the artifact link and a one-line verdict. Give the link in your final message, plus the
   W&B artifact name of the PDF fallback.

## When the watcher prints
- `ANALYZE <experiment>`: do the steps above (one deck per line).
- `RETRY <experiment>`: `python scripts/exp/launch.py --retry <experiment>`; report its output; nothing else.
- `REPORT_FAILURE <experiment>`: nothing finished. `python scripts/exp/build_deck.py --failure <experiment>`
  (publishes the failure report and marks it delivered), then tell the user the failed cells and the likely cause
  (rc 10 setup failed, 11 GPU unusable, 12 data fetch failed, 124 timeout; the `run_status` artifact in the ops
  project has the log tail). Never relaunch beyond what `RETRY` allows.
- `JANITOR destroyed ...`: tell the user which instance was destroyed and why, once.
- `STATUS ...` lines are informational.
