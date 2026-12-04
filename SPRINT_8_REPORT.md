# Sprint 8 — Job Builder and RunSpec

A normal Python script can build a `RunSpec`, enqueue a MuJoCo job, and read the completed report without importing Streamlit. That script is `tests/sprint8_accept.py`. No further architecture split was started.

## Files changed

- `application/__init__.py` — new package, no Streamlit import.
- `application/run_spec.py` — versioned `RunSpec`.
- `application/job_builder.py` — `build_simulation_job`, argv construction, profile writing, enqueue.
- `dashboard/workspace.py` — Simulation Testing builds a `RunSpec` and calls the builder. The old names remain as wrappers.
- `step3_batch_stress.py` — chunk workers apply an explicit payload, including a zero force range and `nominal_baseline`.
- `tests/test_run_spec.py` — contract, queue, worker, CLI, and dashboard-source tests.
- `tests/sprint8_accept.py` — acceptance and smoke script.
- `SPRINT_8_REPORT.md` — this report.

Unchanged on purpose: physics, randomization distributions, task scoring, safety thresholds, controller math, replay, isolation enqueue, and the direct `python step3_batch_stress.py` argument parser.

## Audit checks

| Claim | Result |
| --- | --- |
| `domain_randomization.py`, `tasks.py`, `replay.py`, `investigation.py`, `paired_compare.py`, `robot_profile.py`, `robot_package.py`, `controller_policy.py`, and `job_queue.py` do not import Streamlit | **VERIFIED.** A repository search finds `import streamlit` only in `dashboard/app.py`, `dashboard/workspace.py`, and `run_dashboard.py`. |
| `python step3_batch_stress.py` is a real batch entry point | **VERIFIED.** `--help` still lists the existing flags, and the smoke jobs execute that script. |
| The dashboard owned profile writing, argv construction, and enqueue | **VERIFIED** before the move. Those three now live in `application/job_builder.py`. |
| Worker processes do not inherit parent globals | **VERIFIED.** Pool workers are separate processes. The parent copies the settings it had already applied into each chunk payload. |

## RunSpec schema

`schema_version` is `1`. The object is a dataclass. `to_json` / `from_dict` round-trip it. `validate` raises `ValueError`. Unknown keys are rejected. `initial_perturbation` is derived: it is true only when `nominal_baseline` is false. Supplying the opposite value is a validation error.

| Field | Role | Default when omitted |
| --- | --- | --- |
| `schema_version` | Contract version | `1` |
| `workflow` | `quick`, `stress`, `custom`, or `builtin_go2`. Controls episode limits only | required |
| `simulator` | Label for the only runner | `mujoco`. Any other value is rejected |
| `model_path` | Model file for a rebuilt profile | required except built-in Go2 |
| `profile_path` | Existing profile used in place | built-in Go2 uses `configs/go2.json` |
| `controller` | Built-in name | `pd` |
| `controller_path` | Optional trusted controller file | none. Untrusted files are still refused |
| `episodes` | Batch length | required. Quick 1–20, stress 100–5000 step 100, custom 1–5000, built-in at least 1 |
| `seed` | Experiment seed passed as `--seed` | `42` |
| `mission` | CLI `--task`: `hold`, `walk`, `reach` | `hold` |
| `profile_task` | Profile task: `stance` or `track_ee` | none |
| `kp`, `kd` | Written into a rebuilt profile | none, so the profile generator keeps its own values |
| `test_friction` | Off selects nominal friction | `true` |
| `test_impact` | Off selects scenario `slip_only` and force `(0, 0)` | `true` |
| `sensor_noise_level` | `--sensor-noise` | `0.0` |
| `nominal_baseline` | Adds `--nominal-baseline`. That flag, not `--mode quick`, disables mass jitter, joint perturbation, friction randomization, impact, and sensor noise | `false` |
| `target_height`, `ee_tracking_limit_m`, `saturation_frac_limit`, `target_xyz`, `walk_distance_m` | Profile fields the dashboard already writes | none |

Not fields, because the current job path does not set them:

- Solver and timestep. They are compiled model properties recorded later in the manifest.
- Separate mass or joint ranges. Both follow `nominal_baseline` through the existing `jitter` flag. The constants stay `MASS_JITTER = 0.03` and `JOINT_JITTER_RAD = 0.02`.
- A user-chosen report path. The queue still writes `report.json` inside the job folder.

Missing optional fields keep those defaults. They do not turn on a new disturbance or a new baseline mode.

## Job creation before

1. The Simulation Testing page read widgets.
2. `simulation_settings` forced Quick Test to nominal baseline and Stress Test to the PD controller.
3. `enqueue_stress_job` copied the robot, wrote `profile.json`, chose the scenario, built argv with `--mode quick` and `--seed 42`, and called `blank_job` plus `enqueue_record`.
4. Built-in Go2 skipped the copy and pointed argv at `configs/go2.json` with no `--nominal-baseline`.
5. The queue runner started `step3_batch_stress.py`. `main` copied argparse into process globals.
6. `run_stress_batch_parallel` copied those globals into each chunk payload.
7. `_run_chunk` wrote the payload back onto the worker process and simulated.
8. The parent wrote the same JSON report as before.

A zero force range in that payload was skipped, because `(0, 0)` is false in Python. A one-chunk job still saw the parent's range. A worker process with more than one chunk kept the import default of ±350 N for the recorded bounds. The applied force still came from the specs generated in the parent.

## Job creation after

1. The page still reads the same widgets and calls `simulation_settings`.
2. It constructs a `RunSpec` and calls `build_simulation_job`.
3. The builder validates the spec, resolves the profile, builds the same argv and the same job record, adds `config.run_spec` plus `run_spec.json`, and enqueues through `job_queue`.
4. `step3` is unchanged at the process boundary: argv still sets the parent globals.
5. The chunk payload now includes `nominal_baseline`. `apply_chunk_configuration` applies every range that is present, including `(0, 0)`, and a nominal baseline forces nominal friction, zero noise, zero force, and `jitter=False` inside the worker.

`enqueue_stress_job`, `enqueue_builtin_go2`, `simulation_command`, `disturbance_plan`, and `write_uploaded_profile` still exist. They delegate to the builder, so existing tests keep their import paths. Replay and isolation still use their own enqueue path.

`--mode quick` still means “run the batch and skip OFAT.” Nominal physics is only `--nominal-baseline`. Built-in Go2 does not pass that flag, so mass and joint perturbation stay on.

## Process globals

Still set in the parent from the command line, then copied into the payload:

- `SENSOR_NOISE_LEVEL`, `NOMINAL_FRICTION`, `SEED`, `NOMINAL_BASELINE`
- `ACTIVE_FRICTION_RANGE`, `ACTIVE_FORCE_RANGE`
- `jitter`
- profile path, task name, controller, kp, kd
- stance reference, stance thresholds, impulse configuration
- the per-episode friction and force specs

The worker no longer needs the parent's memory for those. `apply_chunk_configuration` writes them in the worker.

Still module constants, identical in every process that imports the file:

- `MAX_STEPS` (1500), `CHUNK_SIZE` (10)
- `JOINT_JITTER_RAD` (0.02), `MASS_JITTER` (0.03)
- `FRICTION_RANGE` (0.05, 1.0), `LATERAL_FORCE_RANGE` (−350, 350)
- impulse window constants

Still outside the RunSpec, because they configure the queue rather than the episode:

- `ROBO_MAX_MUJOCO_WORKERS`
- `ROBO_JOB_TIMEOUT_S`
- `ROBO_JOB_MEMORY_BYTES`

`PROGRESS_PATH` and `--max-workers` stay on the parent process that owns the pool.

## Backward compatibility

| Check | Result |
| --- | --- |
| `python step3_batch_stress.py --help` still documents `--mode`, `--nominal-baseline`, `--nominal-friction`, `--sensor-noise`, `--scenario`, and `--seed` | **VERIFIED** |
| Existing Quick, Stress, Custom, and built-in Go2 tests still pass, including one real Quick episode and one real Custom episode inside the suite | **VERIFIED** |
| Built-in Go2 argv has no `--nominal-baseline` | **VERIFIED** |
| Uploaded Python outside `controllers/` is refused before a job file is written | **VERIFIED** by the existing gate test |
| Historical `reports/check_go2_walk_safety.json` still has `episodes`, `failure_rate`, `episode_count`, `n_episodes`, `seed`, `kp`, `kd`, `controller`, `mission`, `scenario`, and `run_mode` | **VERIFIED** |
| New reports from the smoke runs contain those same keys, plus the fields added in earlier sprints (`nominal_baseline`, `domain_randomization`, `model_capabilities`) | **VERIFIED** |
| Job JSON keeps `id`, `state`, `argv`, `config`, and the previous config keys. `config.run_spec` is an added object | **VERIFIED** |
| PD comparison line | **VERIFIED** unchanged: `cmd_gap=8.0000 seed=42000130 z 0.2421->0.2702 fail 0->1` |
| Full suite | **VERIFIED:** 178 tests, OK, 57.2 s. The previous suite was 165 tests. The 13 new tests are in `tests/test_run_spec.py`. |

The zero-range fix changes recorded force bounds in a multi-chunk worker when the job requested no impact. The force written into MuJoCo still comes from the parent-generated specs. Single-chunk jobs already used the parent's range.

## MuJoCo smokes

Command: `python tests/sprint8_accept.py all`. The queue was a temporary directory. Streamlit was not imported. All four jobs reached `completed`.

| Kind | Job id | Episodes | `nominal_baseline` | Scenario | Failure rate |
| --- | --- | --- | --- | --- | --- |
| Quick, simple arm, PD, disturbances off | `663db28aa46f` | 1 | true | `slip_only` | 0.0 |
| Custom, simple arm, PD, friction and impact on, noise 0 | `14e7adb26687` | 1 | false | `default` | 1.0 |
| Stress, simple arm, PD, friction, noise 0.03, impact, 100 episodes | `53c814704314` | 100 | false | `default` | 1.0 |
| Built-in Go2, `configs/go2.json`, hold, no baseline flag | `9b47dbc0eecb` | 1 | false | `slip_only` | 0.0 |

**VERIFIED.** The custom and stress failure rates are the simple arm under an external impact, not a failed job. The process exit code was 0. Reports lived only in the temporary queue and were removed with it.

Browser: **NOT VERIFIED.** The dashboard process on port 8765 was started before this change, and its log does not show a reload after `workspace.py` was edited. The submit path was executed by `tests/sprint8_accept.py` and by the unit tests, not by a click in the browser.

## Known limitations

- `enqueue_stress_job` defaults `workflow` to `custom` so older callers are not given a new episode cap. The page passes `quick`, `stress`, or `custom` itself.
- `reproduce_command` still prints a step3 command without `--nominal-baseline`. That string was left as it was.
- Replay and failure isolation do not go through `RunSpec`.
- Direct CLI runs still enter through argparse and parent globals. The worker then receives the payload.
- There is no command-line interface that parses a RunSpec. That was out of scope.
- Solver, timestep, and separate mass or joint ranges are not job inputs.

## What a CLI still needs

A CLI can already call `build_simulation_job(RunSpec(...))` and then read `job["id"]` and the report path. It does not need Streamlit.

Still to build before that CLI is a product:

- An argument parser that fills a `RunSpec` and prints the job id.
- A decision about whether replay and isolation jobs should use the same spec.
- The queue environment (`ROBO_MAX_MUJOCO_WORKERS`, `ROBO_JOB_TIMEOUT_S`, `ROBO_JOB_MEMORY_BYTES`) if the CLI should expose them.
- A reload or restart of the already-running dashboard process if the open page must pick up this submit path.

No CLI, ROS 2, Docker runner, SQLite migration, or further core split was added.
