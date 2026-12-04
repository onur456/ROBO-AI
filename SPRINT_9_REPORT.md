# Sprint 9 — CLI v1

From the repository root, without Streamlit:

```bash
python -m roboai init
python -m roboai validate --config tests/example.yaml
python -m roboai test --config tests/example.yaml
python -m roboai report 1904fef8fbdd
```

On Windows, `roboai.cmd` runs the same module. `test` and `report` use the Sprint 8 `RunSpec` and `build_simulation_job`. They do not call the dashboard.

## Commands

| Command | What it does | Exit |
| --- | --- | --- |
| `roboai init` | Writes `roboai.json`. `--yaml` writes `roboai.yaml`. `--force` replaces an existing file. Without `--force`, a non-interactive run refuses to overwrite. | 0 written, 2 refused |
| `roboai validate` | Checks schema, simulator, built-in controller, model path, and task fit. Does not enqueue. | 0 valid, 1 invalid, 2 missing file |
| `roboai test --config tests/example.yaml` | Converts the file to a `RunSpec`, calls `build_simulation_job`, prints the job id, and waits. `--no-wait` returns while the job is queued. | 0 completed, 1 failed, 2 missing file |
| `roboai report <job-id>` | Reads the queue job and its report. A path to a report JSON is read directly. | 0 completed, 1 failed, 2 missing or not finished |

`init` points at `models/simple_arm.urdf` when that file exists: Quick Test, PD, hold, `track_ee`, one episode, nominal baseline. If that model is absent, `model` is null and the command says what is missing. It does not create a robot or a controller.

Quick, Stress, and Custom keep the dashboard rules. Quick forces nominal baseline, no friction randomization, no impact, and no sensor noise. Stress uses `pd` and does not set nominal baseline. Custom does not set nominal baseline. A file that contradicts its workflow is rejected. Built-in Go2 uses `configs/go2.json` and does not add `--nominal-baseline`. Custom Python controllers are rejected.

The project file is not a second RunSpec. `application/project_config.py` converts it. JSON is the canonical format. YAML support is a flat `key: value` reader in the standard library, because PyYAML is not installed.

`--queue-dir` points the command at a job folder. The background runner started by `--no-wait` on the default queue still watches `queue/jobs`, so a private `--queue-dir` is executed only with `--wait`.

## Real MuJoCo job

**VERIFIED.** `python -m roboai test --config tests/example.yaml --queue-dir %TEMP%\roboai-sprint9-jobs`

| Field | Value |
| --- | --- |
| Job id | `1904fef8fbdd` |
| State | completed |
| Episodes | 1 |
| Task success | 1 |
| Safety failures | 0 |
| Outcome success | 1 |
| Failure rate | 0.0 |
| Controller | pd |
| Mission | hold |
| Workflow | quick, nominal baseline |

`python -m roboai report 1904fef8fbdd --queue-dir %TEMP%\roboai-sprint9-jobs` printed the same figures. The report file was under that temporary job directory.

## Streamlit

**VERIFIED.** `roboai/` and `application/project_config.py` do not mention Streamlit. A fresh process imported `roboai.cli` with `streamlit` absent from `sys.modules`.

Browser: **NOT VERIFIED.** No browser was opened.

## Files

- `roboai/__init__.py`, `roboai/__main__.py`, `roboai/cli.py` — entry point `python -m roboai`
- `roboai.cmd` — Windows wrapper
- `application/project_config.py` — load, defaults, workflow checks, conversion to `RunSpec`
- `tests/example.yaml` — Quick Test of `models/simple_arm.urdf`
- `tests/test_cli.py` — 13 tests
- `README.md` — command usage
- `SPRINT_9_REPORT.md` — this report

`step3_batch_stress.py`, the job builder, and the dashboard submit path were not given a second implementation.

## Tests

**VERIFIED:** `python -m unittest discover -s tests` — 191 tests, OK, 47.2 s. The previous suite was 178. The 13 new tests are in `tests/test_cli.py`.

Covered: CLI import without Streamlit, `init` writes a valid file, `init` does not overwrite, invalid workflow, missing model, blocked Python controller, example config validates, `test` builds a Quick `RunSpec` and calls `build_simulation_job`, `--no-wait` writes a queued job, `--wait` completes a MuJoCo job, `report` reads that job, `report` reads `reports/check_go2_walk_safety.json`, a queued job does not print invented task or safety counts, missing id exits 2, missing subcommand exits 2.

`python step3_batch_stress.py --help` still lists `--nominal-baseline`. The PD line is unchanged: `cmd_gap=8.0000 seed=42000130 z 0.2421->0.2702 fail 0->1`.

## Compatibility

| Check | Result |
| --- | --- |
| Existing batch command | **VERIFIED** still starts with argparse |
| Historical report | **VERIFIED** readable by `roboai report` |
| Quick nominal baseline | **VERIFIED** on job `1904fef8fbdd` |
| Job JSON and report field names | **VERIFIED** unchanged. The CLI only reads them |
| Untrusted Python controllers | **VERIFIED** still blocked |
| Physics and randomization | **VERIFIED** not edited in this sprint |

## Limitations

- The YAML reader accepts one flat mapping. Nested documents, anchors, and multiline strings are rejected. JSON accepts the same keys.
- There is no installed `roboai` entry on `PATH` beyond `roboai.cmd` in the repository.
- `--no-wait` on the default queue hands the job to `python -m job_queue`. That runner does not see a `--queue-dir`.
- Stress omits `episodes` as 100, the smallest legal Stress count. The dashboard slider still defaults to 1000.
- Replay still copies a stored argv and calls `enqueue_record` itself. The full suite's replay test started `python -m job_queue` (pid 17192). That process was stopped after the suite.
- Solver, timestep, and separate mass or joint ranges are still not job inputs.

## Next sprint

Keep the next change small. Replay and one-parameter isolation still build their own queue records. Point those submissions at the existing job builder, and keep their stored argv and comparison behavior. Do not start ROS 2, Docker, SQLite, or a second simulation path.
