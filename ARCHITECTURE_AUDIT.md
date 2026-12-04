# Robo AI Architecture Audit and Migration Plan

Audit date: 2026-12-04. Scope is the repository at `c:\Users\HP\Desktop\Robo AI mvp` as it exists on disk. No application modules were added or changed for this audit.

Status labels used below:

- **VERIFIED** — read in the current source, or checked on disk.
- **PARTIALLY VERIFIED** — the code path exists; this audit did not re-execute that path end to end.
- **NOT IMPLEMENTED** — no matching code was found.
- **PROPOSED** — a future design. It is not in the repository.

A full `python -m unittest discover -s tests` run in this workspace on 2026-12-04 reported **165 tests, OK, 50.3 s**. This audit counted **165** `def test_` methods across `tests/` and did not re-execute the suite.

---

## 1. Executive Summary

Robo AI today is a local MuJoCo 4.0.1 batch tester with a file-backed job queue and a Streamlit dashboard. The physics, scoring, domain record, replay comparison, and queue runner already run without Streamlit. The gap is that the dashboard module also owns job construction: robot-folder copy, profile JSON, argv, and enqueue. There is no `roboai` CLI, no SQLite catalog, no Docker runner, no ROS 2 adapter, and no execution of uploaded Python controllers.

The safest migration is to extract the pure modules first, then split `step3_batch_stress.py` behind a simulator port while keeping its CLI flags, then move job construction out of `dashboard/workspace.py` into a library both the dashboard and a future CLI call. Process Runner and Docker Runner should share the job record that `job_queue.py` already writes. Historical JSON reports, manifests, and the four outcome labels must keep their readers.

What is ready to move with a thin wrapper:

- `domain_randomization.py`, `tasks.py`, `replay.py`, `investigation.py`, `paired_compare.py`, `client_report.py`, `robot_profile.py`, `robot_package.py`, `controller_policy.py`, `job_queue.py`.

What blocks a clean Core / Dashboard split:

- `dashboard/workspace.py` (2336 lines) imports Streamlit at module level and also implements `simulation_command`, `enqueue_stress_job`, profile writing, and upload materialization (`dashboard/workspace.py` lines 18, 1221, 1306, 1611).
- `step3_batch_stress.py` (6390 lines) is the simulator, the episode loop, the batch scheduler, the OFAT/grid tooling, and the CLI in one process-global module.

Highest-priority next step: one library function that builds a job from a robot profile and test settings, with no Streamlit import, and keep the current argv so existing reports and tests stay valid.

---

## 2. Current Repository Structure

The repository is a flat Python package plus `dashboard/`, `controllers/`, `configs/`, `models/`, `tests/`, and `docs/`. There is no `core/`, `runner/`, `adapters/`, or `cli/` tree. **VERIFIED** by the file listing.

| Path | Lines | Responsibility |
| --- | ---: | --- |
| `step3_batch_stress.py` | 6390 | MuJoCo load, episode loop, randomization application, batch pool, OFAT/grid modes, CLI |
| `dashboard/workspace.py` | 2336 | Dashboard UI plus job construction and enqueue |
| `step4_ai_diagnose.py` | 1522 | Offline diagnosis markdown from an OFAT-style report; optional Gemini call |
| `domain_randomization.py` | 840 | Sample/applied records, capability flags, association analysis |
| `job_queue.py` | 515 | File queue, subprocess launch, timeout, worker cap |
| `controllers.py` | 511 | Built-in PD and file-based controller loading |
| `paired_compare.py` | 439 | Seed-paired McNemar / Holm comparison |
| `investigation.py` | 431 | Failure view, one-parameter isolation, paired conclusion |
| `replay.py` | 376 | Manifest and report comparison |
| `robot_package.py` | 262 | Build and validate a robot profile from MJCF/URDF |
| `robot_profile.py` | 183 | Load profile JSON |
| `tasks.py` | 174 | Hold, walk, and reach scoring |
| `client_report.py` | 158 | Short client-facing failure summary |
| `dashboard/app.py` | 120 | Streamlit landing page, then `render_workspace` |
| `process_limits.py` | 102 | Optional Windows job-object memory cap |
| `run_dashboard.py` | 71 | `python -m streamlit run dashboard/app.py` |
| `controller_policy.py` | 62 | Refuse untrusted controller specs |
| `configs/*.json` | — | Shipped profiles: `go2.json`, `arm_reach.json`, `robot_arm.json`, `humanoid.json`, `my_urdf_robot.json` |
| `models/simple_arm.urdf` | — | Small arm used by tests |
| `controllers/scripted_walker.py`, `controllers/scripted_reacher.py` | — | Shipped task controllers |
| `requirements.txt` | — | numpy 2.4.6, mujoco 4.0.1, pandas 3.1.1, plotly 7.2.0, statsmodels 0.15.0, streamlit 1.67.0; `google-genai` commented as optional |
| `docs/data_contract.md` | — | Field list for the older OFAT shape of `reports/batch_failures.json` |
| `reports/` | — | JSON reports. Gitignored (`.gitignore` lines 6–7). Present on this machine, including `check_go2_walk_safety.json` and `batch_failures.json` |
| `queue/jobs/` | — | Job records, copied robots, logs, per-job reports. Gitignored (`.gitignore` lines 12–13). 27 `*.json` job records on this machine |
| `investigations/` | — | Saved investigation JSON (`7087c70bbe1b.json`, `panda_kp_example.json`) |
| `temp/` | — | Upload scratch. Gitignored |

### Entry points

| Entry | What starts | Evidence |
| --- | --- | --- |
| `python step3_batch_stress.py` | One simulation batch in-process, then a process pool for chunks | `parse_args` at `step3_batch_stress.py` lines 496–636 |
| `python -m job_queue` | Long-running queue pump | `job_queue.py` lines 474–479 and 514–515 |
| `python run_dashboard.py` | Streamlit | `run_dashboard.py` lines 35–45 and 62–63 |
| `python dashboard/app.py` via Streamlit | Landing page, then workspace | `dashboard/app.py` lines 109–116 |

### Module notes

**`step3_batch_stress.py`.** Responsibility: compile a model, reset, step MuJoCo, apply friction and impacts, call the controller, score the task, write one JSON report. Main types are functions, not classes. The episode body is `simulate_episode` (defined at line 1938). The batch body is `run_stress_batch` (line 3156) and `run_stress_batch_parallel` (line 3481). Workers enter through `_run_chunk` (line 3366). Depends on `mujoco`, `numpy`, `controllers`, `robot_package`, `robot_profile`, `tasks`, and, at report time, `domain_randomization`. Nothing in this file imports Streamlit. **VERIFIED.**

**`dashboard/workspace.py`.** Responsibility: render Batch Analysis, A/B Comparison, Failure Investigation, Simulation Testing, and the queue panel, and also build the argv those buttons launch. Depends on `streamlit`, `pandas`, `plotly`, `client_report`, `paired_compare`, `step3_batch_stress.wilson_ci`, and `tasks.outcome_case` at import time (lines 16–27). `job_queue`, `robot_package`, and `investigation` are imported inside functions. Callers: `dashboard/app.py` and `tests/test_simulation_testing.py`, `tests/test_dashboard_smoke.py`.

**`job_queue.py`.** Responsibility: persist a job JSON, start at most one runner process, launch each job as a subprocess, kill it after `ROBO_JOB_TIMEOUT_S` (default 1800 s, lines 305–309 and 433–439), and write a manifest when the report exists (lines 361–372). Depends on the standard library, and lazily on `replay`, `controller_policy`, and `process_limits`. It does not import Streamlit. **VERIFIED.**

**`controllers.py`.** `StanceController` (line 27), `JointPDController` (line 43), `StanceShiftController` (line 83), `CallableController` (line 92), `make_controller` (line 494). Can import a `path.py:Name` spec (lines 158–194 and 494). The queue policy blocks that path for anything outside the repo. **VERIFIED.**

**`controller_policy.py`.** `controller_is_trusted` (line 34) allows only `pd`, `stance_shift`, `walk`, `reach`, or a `.py` file under this repo's `controllers/` or `controllers.py` (lines 14 and 24–32). The refusal text states there is no filesystem jail (lines 15–21). **VERIFIED.**

**`domain_randomization.py`.** `sample_friction_force_stream` (line 70), `episode_domain` (line 149), `model_capabilities` (line 345), `run_configuration` (line 380), `analyze_report` (line 593), `compare_experiments` (line 778). Depends on `numpy` only. Does not import MuJoCo or Streamlit. **VERIFIED.**

**`tasks.py`.** `HoldPoseTask`, `WalkForwardTask`, `ReachTargetTask`, `outcome_case` (line 129). Four outcomes: `success`, `task_only`, `safety_only`, `both`. **VERIFIED.**

**`replay.py`.** `build_manifest` (line 123), `compare_reports` (line 271). `CONTINUATION_NOTE` (lines 117–119) states that qpos, qvel, actuator state, and time at the failure step are not stored. `exact_continuation` is hardcoded `False` (line 173). **VERIFIED.**

**`investigation.py`.** `failure_view` (line 98), `isolation_profiles` (line 191), `compare_conditions` (line 397), `save_investigation` (line 420). No Streamlit import. **VERIFIED.**

**`paired_compare.py`.** `compare_runs` (line 257), `run_compare_files` (line 416). This is the regression-style before/after test. It is not a stored baseline database. **VERIFIED.**

**`robot_package.py` / `robot_profile.py`.** Profile build sets `impulse_mode` to `"base"` for a stance package and `"none"` otherwise (`robot_package.py` line 85). `RobotProfile._impulse_mode` defaults manipulators to `"none"` (`robot_profile.py` lines 160–163). **VERIFIED.**

**`process_limits.py`.** Memory cap is off unless `ROBO_JOB_MEMORY_BYTES` is set (lines 13–16). The module docstring says the child keeps the Windows account, filesystem, and network (lines 1–5). **VERIFIED.** Windows-only application (line 28). **VERIFIED** in source; not re-tested on another OS.

**`step4_ai_diagnose.py`.** Separate, older classifier (`classify_failure` at line 131) and a markdown writer. Optional `ask_gemini` (line 1469). `google-genai` is listed as not installed in `requirements.txt`. **PARTIALLY VERIFIED:** the functions exist; this audit did not call Gemini.

**`client_report.py`.** Text summary from episode rows. Used by the dashboard. **VERIFIED** by import at `dashboard/workspace.py` line 24.

**`step1_smoke.py`, `step2_failure_capture.py`.** Older scripts beside the batch runner. They are not the dashboard or queue entry points. **PARTIALLY VERIFIED:** present on disk; not traced as part of the current Simulation Testing path.

---

## 3. Current Architecture Diagram

```mermaid
flowchart TB
  subgraph ui [Dashboard]
    APP["dashboard/app.py"]
    WS["dashboard/workspace.py"]
    APP --> WS
  end

  subgraph submit [Job construction inside the dashboard module]
    CMD["simulation_command"]
    ENQ["enqueue_stress_job"]
    WS --> CMD
    WS --> ENQ
  end

  subgraph queue [Process queue]
    JQ["job_queue.py"]
    ENQ --> JQ
    JQ --> CHILD["subprocess: step3_batch_stress.py"]
  end

  subgraph sim [Simulation process]
    CHILD --> S3["step3_batch_stress.py"]
    S3 --> MJ["MuJoCo 4.0.1"]
    S3 --> CTRL["controllers.py"]
    S3 --> TASKS["tasks.py"]
    S3 --> DOM["domain_randomization.py"]
    S3 --> PROF["robot_profile.py / robot_package.py"]
  end

  subgraph after [After the report exists]
    JQ --> REPLAY["replay.py manifest and compare"]
    WS --> INV["investigation.py"]
    WS --> PAIR["paired_compare.py"]
    S3 --> REPORT["report.json"]
    REPORT --> WS
  end
```

Direct use, with no dashboard, is the same simulation box:

```mermaid
flowchart LR
  USER["python step3_batch_stress.py"] --> S3["step3_batch_stress.py"]
  S3 --> REPORT["reports/*.json or --report"]
```

**VERIFIED:** `step3_batch_stress.py` has its own `argparse` (`parse_args`, lines 496–636) and does not import Streamlit. The dashboard always launches that script with `--mode quick` (`simulation_command`, `dashboard/workspace.py` lines 1314–1320). In that script, `quick` means "main batch only", not "nominal physics". Nominal physics is the separate `--nominal-baseline` flag (lines 608–614).

---

## 4. Dependency Map

```mermaid
flowchart TD
  APP["dashboard/app.py"] --> WS["dashboard/workspace.py"]
  WS --> ST["streamlit, pandas, plotly"]
  WS --> CR["client_report.py"]
  WS --> PC["paired_compare.py"]
  WS --> S3W["step3_batch_stress.wilson_ci"]
  WS --> TASKS["tasks.py"]
  WS --> JQ["job_queue.py"]
  WS --> INV["investigation.py"]
  WS --> RP["robot_package.py"]
  WS --> POL["controller_policy.py"]

  JQ --> REPLAY["replay.py"]
  JQ --> POL
  JQ --> LIM["process_limits.py"]
  JQ --> S3PROC["subprocess step3_batch_stress.py"]

  S3["step3_batch_stress.py"] --> MJ["mujoco"]
  S3 --> CTRL["controllers.py"]
  S3 --> TASKS
  S3 --> PROF["robot_profile.py"]
  S3 --> PKG["robot_package.py"]
  S3 --> DOM["domain_randomization.py"]
  PKG --> PROF
  PKG --> MJ

  INV --> DOM
  REPLAY --> MJ
```

`replay.build_manifest` calls `model_settings`, which reads a MuJoCo model (`replay.py` lines 88 and 132). So the manifest builder depends on MuJoCo even though comparison of two JSON files does not need to step the simulator. **VERIFIED.**

### Streamlit coupling

| Question | Finding | Status |
| --- | --- | --- |
| Does simulation logic import Streamlit? | No import in `step3_batch_stress.py`, `domain_randomization.py`, `tasks.py`, `controllers.py`, `job_queue.py`, `replay.py`, or `investigation.py` | **VERIFIED** |
| Can a batch run without the dashboard? | Yes. `python step3_batch_stress.py` is a complete entry | **VERIFIED** |
| Does the queue depend on the dashboard? | No. `enqueue_record` and `serve` live in `job_queue.py`. The dashboard calls them | **VERIFIED** |
| Is `st.session_state` inside the physics loop? | No. Uses are in `dashboard/workspace.py` (lines 611, 826–840, 1752–1758, 1904) and `dashboard/app.py` (lines 105–113) | **VERIFIED** |
| Can job construction be imported without Streamlit? | No. `enqueue_stress_job` lives in `dashboard/workspace.py`, which imports Streamlit at line 18 | **VERIFIED** |

`st.session_state` holds UI state: the open report path, the selected episode, which queue reports were already noticed, and a login flag that only means "the local workspace button was pressed". It is not authentication. `dashboard/app.py` lines 98–106 say sign-in is not configured and jobs are not separated by user. **VERIFIED.**

### Cycles

No import cycle among the simulation modules. The only backward edge is lazy: `job_queue._finish` imports `replay` after a job completes (`job_queue.py` lines 366–371). `replay.py` does not import `job_queue`. **VERIFIED.**

`dashboard/workspace.py` imports `step3_batch_stress` for `wilson_ci` while `step3_batch_stress` does not import the dashboard. That is a one-way edge, and it pulls the whole 6390-line module into the UI process. **VERIFIED.**

### Functions with too many responsibilities

| Function or module | What is mixed | Status |
| --- | --- | --- |
| `step3_batch_stress.py` | Model I/O, PD math, safety rules, domain application, multiprocessing, OFAT, CSV/SVG, CLI | **VERIFIED** |
| `simulate_episode` | Reset, mass write, friction write, impact window, controller call, task score, domain record | **VERIFIED** (definition at line 1938; body continues through the domain write near line 2535) |
| `main` in `step3_batch_stress.py` | Argparse side effects on process globals, model load, every `--mode`, report stamp | **VERIFIED** |
| `dashboard/workspace.py` | Rendering, pricing, profile generation, subprocess argv, queue polling | **VERIFIED** |
| `step4_ai_diagnose.py` | A second failure taxonomy plus report prose plus an optional network call | **VERIFIED** |

Process globals in `step3_batch_stress.py` (`NOMINAL_FRICTION`, `NOMINAL_BASELINE`, `SENSOR_NOISE_LEVEL`, `ACTIVE_CONTROLLER`, `PROFILE`) are copied into the worker payload because child processes do not see the parent's later assignments. `_run_chunk` reloads them (lines 3366–3374). A future library API has to pass that payload explicitly or the workers will drift. **VERIFIED.**

---

## 5. Current Simulation Workflow

1. A profile JSON names the model, task, gains, and `impulse_mode`. Shipped examples are `configs/go2.json` and `configs/arm_reach.json`. `RobotProfile` loads them (`robot_profile.py` line 65).
2. `load_robot_model` compiles MJCF or URDF with MuJoCo (`step3_batch_stress.py` line 1264). **VERIFIED** in source. Tests compile Go2, Panda, and `models/simple_arm.urdf`. **PARTIALLY VERIFIED** for this audit: those tests exist and last passed on 2026-12-04; this audit did not re-run them.
3. `generate_episode_specs` draws friction and lateral force from one seeded stream via `domain_randomization.sample_friction_force_stream`. Episode seed is `SEED * 1_000_003 + episode` (`episode_seed`, line 774).
4. `simulate_episode` resets to the stance keyframe (`reset_to_stance`, line 1142), optionally scales torso mass and perturbs joint `qpos` when `jitter` is true (around lines 1997–2022), writes sliding friction (`apply_episode_friction`, line 1098), and writes `data.xfrc_applied` only when `impulse_mode` is not `"none"` (around lines 2116–2123).
5. Each step builds an observation in `joint_observation` (line 1440): `q`, `v`, and `time`, plus optional Gaussian noise. `command_from_controller` (line 1596) calls `controller.act` and copies the vector into `data.ctrl`.
6. `tasks.outcome_case` labels the episode. The report stores the episode, including a `domain` object from `episode_domain`.
7. `run_configuration` and `analyze_report` are attached at the end of `main`. `model_capabilities` records whether an external impact can be written.

`--nominal-baseline` forces nominal friction, zero sensor noise, a zero force range, and `jitter=False` for the quick-mode batch (`step3_batch_stress.py` around lines 6016–6021 and 6257–6263). Stress and Custom from the dashboard do not pass that flag. Built-in Go2 uses `enqueue_builtin_go2` and does not pass it (`dashboard/workspace.py` line 1012). **VERIFIED** in the Sprint 6.1 code and tests.

Control kind is detected, not selected. `actuator_command_kind` (line 1461) returns `"torque"` or `"position"` from MuJoCo bias type. There is no velocity-command mode and no per-controller rate other than the model timestep. **VERIFIED.**

---

## 6. Current Job Queue Architecture

```mermaid
sequenceDiagram
  participant UI as workspace.py
  participant Disk as queue/jobs
  participant Runner as python -m job_queue
  participant Sim as step3_batch_stress.py

  UI->>Disk: copy robot folder, write profile.json
  UI->>Disk: blank_job JSON state=queued, argv
  UI->>Runner: ensure_runner if not alive
  Runner->>Disk: pump_once under jobs.lock
  Runner->>Sim: Popen argv plus --max-workers and --progress
  Sim->>Disk: progress.json and report.json
  Runner->>Disk: state=completed or failed, manifest, replay compare
```

| Step | Where | Status |
| --- | --- | --- |
| Job id | `uuid.uuid4().hex[:12]`, `job_queue.new_job_id` line 206 | **VERIFIED** |
| Record | `blank_job` lines 482–511: state, argv, paths, config | **VERIFIED** |
| Enqueue | `enqueue_record` lines 214–219 writes JSON, then `ensure_runner` | **VERIFIED** |
| Runner process | `Popen([sys.executable, "-m", "job_queue"])` lines 244–251. Pid file `queue/runner.pid` | **VERIFIED** |
| Launch | `_launch` lines 381–414. Refuses untrusted `--controller`. Appends `--max-workers` and `--progress` | **VERIFIED** |
| Arguments | The dashboard builds them in `simulation_command` (`dashboard/workspace.py` lines 1306–1342): `--mode quick`, `--config`, `--episodes`, `--scenario`, `--controller`, `--task`, `--sensor-noise`, `--report`, `--seed 42`, optional `--nominal-friction`, `--nominal-baseline`, `--job-id` | **VERIFIED** |
| Progress | Child writes JSON `done` / `total`. The runner reads it (`_read_progress`, lines 254–261). `done` is an episode count, not a job state | **VERIFIED** |
| Timeout | `ROBO_JOB_TIMEOUT_S`, default 1800 s. `_kill_job` then state `failed` (lines 433–439) | **VERIFIED** |
| Other errors | Non-zero exit or missing report becomes `failed` with the log tail (`_finish`, lines 350–378). Start failure is caught as `OSError` (lines 462–468) | **VERIFIED** |
| Results | `queue/jobs/<id>/report.json`, plus `result` summary and `manifest` on the job JSON | **VERIFIED** |
| Cancel by the user | No cancel function and no cancel control. The only stop path found is the timeout kill | **NOT IMPLEMENTED** |
| Isolation | A normal subprocess of the same user. Optional Windows memory cap. Docstring in `controller_policy.py` lines 1–7 and `process_limits.py` lines 1–5 | **VERIFIED** as a process runner, not a sandbox |
| Docker | No Docker references in Python sources | **NOT IMPLEMENTED** |
| Dashboard independence | The runner does not import Streamlit. The code that creates a simulation job does | **VERIFIED** |

Worker cap: `ROBO_MAX_MUJOCO_WORKERS` or the CPU count (`worker_cap`, lines 26–30). Chunk size is 10 (`CHUNK_SIZE`, line 20). Jobs wait while the cap is full (`assign_workers`, lines 40–45). **VERIFIED.**

---

## 7. Current Storage Architecture

There is no SQLite database. A search of `*.py` found no `sqlite`, `docker`, or `rclpy`. **NOT IMPLEMENTED.**

| Data | Where it lives | Notes |
| --- | --- | --- |
| Job metadata | `queue/jobs/<id>.json` | State, argv, config, result summary, manifest, replay verdict |
| Job workspace | `queue/jobs/<id>/` | Copied robot, `profile.json`, `report.json`, `progress.json`, `log.txt` |
| Batch report | That `report.json`, or `reports/*.json` for CLI runs | One JSON document. Episodes are an array inside it for current runs |
| Older OFAT report | `reports/batch_failures.json` | `docs/data_contract.md` describes `parameter_sweeps` outcomes, not a root `episodes` array |
| Manifest | Embedded in the job JSON by `build_manifest`. Not a separate required file | `job_queue.py` lines 366–368 |
| Domain audit | Inside each episode's `domain` object | Requested, sampled, applied, unsupported, disabled |
| Investigation | `investigations/*.json` via `save_investigation` | Optional |
| Episode traces | Inside the episode dict when a trace is recorded (`z`, `y`, `roll`, `pitch` in `simulate_episode`) | Not separate artifact files |
| Full MuJoCo state | Not stored | `replay.py` lines 34–37 and 117–119 |
| In-memory only | Runner maps `_PROCS` and `_LOGS` (`job_queue.py` lines 22–23). UI selection in `st.session_state` | Lost when the process stops. Job JSON remains |

Duplication that matters for a migration:

- The robot folder is copied into every job (`enqueue_stress_job` uses `shutil.copytree` in `dashboard/workspace.py` around lines 1652–1656).
- The job JSON repeats outcome counts that are also in `report.json`.
- `wilson_ci` is implemented in `domain_randomization.py` (line 496), `step3_batch_stress.py` (line 699), and `step4_ai_diagnose.py` (line 350).
- Failure language exists twice: `tasks.outcome_case` (four outcomes) and `step4_ai_diagnose.classify_failure` (friction / roll categories for the markdown report).

`reports/` and `queue/` are gitignored, so a fresh clone does not contain historical reports. Tests that open `reports/check_go2_walk_safety.json` depend on those local files. **VERIFIED** by `.gitignore` and by the files present on this machine.

---

## 8. Current Controller Architecture

```mermaid
flowchart LR
  OBS["joint_observation q, v, time"] --> ACT["controller.act"]
  TASK["task action dict or q target"] --> ACT
  ACT --> CTRL["data.ctrl"]
  CTRL --> MJ["mj_step"]
```

| Piece | Current behavior | Status |
| --- | --- | --- |
| Interface | `reset()` and `act(obs, step, dt, task_action) -> ndarray` (`controllers.py` lines 27–40) | **VERIFIED** |
| Built-ins | `pd`, `stance_shift`, `walk`, `reach` (`CONTROLLER_NAMES`, line 22) | **VERIFIED** |
| Observation | `q`, `v`, `time` only (`joint_observation`, `step3_batch_stress.py` lines 1448–1458) | **VERIFIED** |
| Task payload | Joint target, or a dict with base pose and, for reach, `ee_pos` and `jacobian` (`_task_action_for_step`, lines 1570–1593) | **VERIFIED** |
| Command | One finite vector of length `model.nu`, written to `data.ctrl` (lines 1616–1629) | **VERIFIED** |
| Position vs torque | Inferred from the actuator (`actuator_command_kind`, line 1461). The controller does not declare a mode | **VERIFIED** |
| Velocity command | No velocity interface | **NOT IMPLEMENTED** |
| Rate | Model timestep. No separate controller rate or decimation | **NOT IMPLEMENTED** |
| Timeout of `act` | No per-step deadline around `controller.act` | **NOT IMPLEMENTED** |
| Reset | `reset()` exists on the protocol. The episode calls the controller through `make_controller` inside the worker | **PARTIALLY VERIFIED** |
| Uploaded Python | Loader exists (`_load_file_module`, line 158). Queue and dashboard refuse it (`controller_is_trusted`, `controller_policy.py` lines 34–45) | **VERIFIED** as blocked |
| ROS 2 topics | No ROS imports or topic mapping | **NOT IMPLEMENTED** |

Shipped external-style files under `controllers/` are trusted because they live in the repo (`_shipped_file`, `controller_policy.py` lines 24–32). An arbitrary path is not. **VERIFIED.**

Joint mapping for a profile is the actuator name list in the package (`robot_package.py`, actuator names from the compiled model). The PD law uses actuator order, not a user-supplied map. **VERIFIED.**

---

## 9. Core Separation Plan

Target shape, **PROPOSED**. Do not create these directories until a migration step says so.

```text
core/          pure decisions and records
runner/        process and, later, docker execution
adapters/      mujoco, python controller, ros2 controller
cli/           roboai commands
storage/       job index and artifact paths
dashboard/     Streamlit only
```

### Move with a wrapper, behavior unchanged

These modules have no Streamlit import and a stable job for callers:

| Module | Future home | Compatibility to keep |
| --- | --- | --- |
| `domain_randomization.py` | `core/randomization` | `episode_domain` JSON keys, `analyze_report` warning text, `proven_root_cause: false` |
| `tasks.py` | `core/testing` | `outcome_case` strings |
| `replay.py` | `core/replay` | Verdict strings `exact`, `close`, `different`, `unavailable`; historical self-compare stays `exact` |
| `investigation.py` | `core/analysis` | Isolation still changes one numeric field |
| `paired_compare.py` | `core/regression` | McNemar / Holm output fields |
| `client_report.py` | `core/analysis` | Summary text used by the dashboard |
| `robot_profile.py`, `robot_package.py` | `adapters/simulators/mujoco` or `core/contracts` | Profile JSON fields, including `impulse_mode` |
| `controller_policy.py` | `adapters/controllers` | Refusal of untrusted files until a sandbox exists |
| `job_queue.py` | `runner/process` | Job JSON fields and `queue/jobs` paths |
| `process_limits.py` | `runner/process` | Off unless `ROBO_JOB_MEMORY_BYTES` is set |

"Without changes" means the public functions and JSON stay. The file can later move if imports are re-exported from the old path.

### Refactor before moving

| Code | Why | Proposed interface |
| --- | --- | --- |
| `simulation_command`, `enqueue_stress_job`, `write_uploaded_profile`, `disturbance_plan` in `dashboard/workspace.py` | They are core operations trapped behind `import streamlit` | `submit_test(profile, settings) -> job` in a module the dashboard imports |
| `step3_batch_stress.py` globals and `_run_chunk` payload | Workers depend on a hand-copied dict | A `RunSpec` dataclass passed to the child |
| `simulate_episode` | Physics, scoring, and domain recording are one function | Keep the function as the compatibility entry; split internally into reset, step, score |
| `wilson_ci` copies | Three implementations | One function. Keep the numeric formula |
| `replay.model_settings` | Manifest building imports MuJoCo | Pass settings in, so comparing JSON does not compile a model |

### Rewrite only when the behavior cannot be wrapped

| Gap | Why a wrapper is not enough |
| --- | --- |
| Docker Runner | Nothing isolates the filesystem or network today |
| ROS 2 adapter | No topic graph, clocks, or joint map |
| SQLite catalog | All queries are "read this JSON file" |
| User cancel | No job-control operation other than timeout kill |
| Full-state replay | The episode record does not contain `qpos` / `qvel` / `act` / `time` |
| Uploaded Python execution | The loader is intentionally blocked |

### Interfaces to add

**PROPOSED.**

```text
Simulator.prepare(profile) -> PreparedModel
Simulator.run_episode(prepared, episode_spec, controller) -> EpisodeResult
Controller.act(observation, task_action, dt) -> Command
JobStore.create / get / list / update
Runner.submit(job_spec) -> job_id
Runner.cancel(job_id) -> None
```

`EpisodeResult` should be the current episode dict so old reports remain readable.

### APIs to freeze

- CLI flags of `step3_batch_stress.py`, especially `--mode`, `--config`, `--episodes`, `--scenario`, `--controller`, `--task`, `--nominal-friction`, `--nominal-baseline`, `--sensor-noise`, `--seed`, `--report`, `--job-id`.
- Job JSON keys in `blank_job` (`job_queue.py` lines 493–510).
- Outcome strings from `outcome_case`.
- Domain parameter names: `ground_friction`, `lateral_impact`, `impact_timing`, `torso_mass_scale`, `joint_position_perturbation`, `joint_position_noise`, `joint_velocity_noise`.
- Replay verdict vocabulary.
- Safety and reach numbers already stored in `configs/go2.json` and `configs/arm_reach.json`. This audit did not change them. Do not retune them during the move.
- `controller_is_trusted` until a real sandbox exists.

---

## 10. Runner Architecture Proposal

**PROPOSED.** The current queue is already a Process Runner. Formalize it; do not replace it in the first migration step.

### Job protocol, shared by Process Runner and Docker Runner

One JSON document, extending `blank_job` rather than inventing a second queue:

```text
id, state, created_at, started_at, finished_at
argv or structured spec
config
episodes, workers_wanted, workers_assigned
report_path, progress_path, log_path
result, error, manifest, replay
isolation: "process" | "docker"
image: optional, docker only
limits: timeout_s, memory_bytes
```

Rules:

- The core submits the spec. It does not spawn processes.
- Both runners write the same progress JSON (`done`, `total`) and the same `report.json`.
- Both runners call the same `controller_is_trusted` check until the Docker path is the only place untrusted code may run.
- Exit codes and the timeout path stay as in `_finish` and `_kill_job`.
- A new `cancel` operation kills the process group, or `docker kill`, and sets state `failed` with a cancel reason. Today this operation does not exist.

### Process Runner

Keep `python -m job_queue`, `queue/jobs`, and the worker cap. The child remains `step3_batch_stress.py` until that file is split. After the split, the child can be `python -m roboai.runner.worker`, still accepting the same flags.

This runner is for trusted code: built-ins and, later, a company-approved controller package. It is not a sandbox. That matches `controller_policy.py` lines 1–7.

### Docker Runner

**NOT IMPLEMENTED. PROPOSED.**

- Same job JSON.
- The runner creates a container with the job directory mounted read-only except `report.json`, `progress.json`, and `log.txt`.
- Network off by default.
- Memory and CPU limits mapped from `ROBO_JOB_MEMORY_BYTES` and `workers_wanted`.
- MuJoCo and the robot assets live in the image or in the mounted job folder.
- The container entrypoint is the same worker command as the process runner.

Do not start this until the worker can run from a mounted directory without writing `reports/batch_failures.json` by default. `--report` already selects the output path (`step3_batch_stress.py` lines 575–581). **VERIFIED.**

### Core / Runner boundary

```text
core builds JobSpec
runner.submit(JobSpec) -> JobRecord
runner.poll(job_id) -> JobRecord
runner.cancel(job_id) -> JobRecord
core reads report_path; core does not know Popen or docker
```

The dashboard becomes a client of `submit` and `poll`. Streamlit fragments may keep polling every 2 seconds (`render_job_queue` is a `st.fragment` at `dashboard/workspace.py` line 1737). **VERIFIED** that the fragment exists. The interval is a UI choice.

---

## 11. Python and ROS 2 Integration Design

**PROPOSED.** Do not enable uploaded Python or add ROS 2 in the current tree.

### Controller port

Keep the existing call shape so built-ins do not change:

```text
reset(episode_seed) -> None
act(observation, task_action, step, dt) -> Command
close() -> None
```

`Command` is a vector of length `nu` plus a declared kind: `position`, `velocity`, or `torque`. Today only the vector exists, and the kind is inferred from the model (`actuator_command_kind`). A first adapter should keep writing `data.ctrl` and reject a kind the actuator cannot accept.

### Observation and command

Current observation, which the Python adapter must keep producing for built-ins:

```text
q: actuated positions
v: actuated velocities
time: data.time
```

Current task action, passed beside the observation:

```text
q, base_x, base_y, base_yaw
reach only: body, ee_pos, jacobian, command
```

Joint map: profile `joint_names` in actuator order. The adapter fails the episode if the controller returns the wrong length. That check already exists (`command_from_controller`, lines 1624–1628).

Control rate: **PROPOSED** field `control_decimation` on the profile, default 1, meaning every MuJoCo step. Not in the code today.

Timeout: **PROPOSED** per-`act` deadline. A timeout fails the episode with a controller error and does not write a partial command. Not in the code today.

Reset lifecycle:

1. Simulator reset and domain writes.
2. `controller.reset()`.
3. Step loop.
4. `controller.close()` in a `finally` block.

Built-in `reset` is a no-op (`JointPDController.reset`, `controllers.py` lines 59–60). **VERIFIED.**

### Python Controller Adapter

Wrap `make_controller` and `CallableController`. Two trust levels:

| Level | What may run | Where |
| --- | --- | --- |
| Trusted | Built-ins and repo files under `controllers/` | Process Runner, as today |
| Untrusted upload | A user `.py` file | Docker Runner only, after it exists |

Until the Docker Runner exists, `controller_is_trusted` stays the gate. Turning the loader on inside the current subprocess would give that code the user's filesystem, environment, network, and other job folders. The current refusal text is accurate (`controller_policy.py` lines 15–21). **VERIFIED.**

Safe execution, when it is built, needs at least: a container or other OS jail, a read-only model mount, no host environment secrets, a CPU and memory limit, a wall clock for the episode, and no network. A `multiprocessing` child is not that jail. **PROPOSED.**

### ROS 2 Controller Adapter

**NOT IMPLEMENTED. PROPOSED.**

- The simulator owns the clock. Publish `Observation` and the task action at the control rate.
- Subscribe to `Command` with a deadline. A missed deadline holds the last legal command or fails the episode; pick one and record it in the report. Do not silently mix both.
- Joint names on the messages match the profile order.
- `reset` is a latched message, then wait until the controller acknowledges or the reset timeout fires.
- The adapter process is outside the MuJoCo step loop so a stuck callback cannot hold the GIL across `mj_step` without a timeout.
- Record the ROS distribution, interface package hash, and topic names in the manifest. `build_manifest` has no ROS fields today (`replay.py` lines 140–175).

This design does not choose topic names, a ROS distribution, or `ros2_control` versus raw topics. Those are open decisions in section 17.

---

## 12. Local Storage Proposal

**PROPOSED.** Do not migrate files in this step.

```text
workspace/
  roboai.sqlite          jobs, runs, artifacts index
  artifacts/
    <job_id>/
      profile.json
      robot/             copied or content-addressed model
      report.json        full batch report, current schema
      episodes.jsonl     optional later split of the episodes array
      progress.json
      log.txt
      manifest.json      copy of build_manifest, also indexed
      traces/            only if a trace is requested
  reports/               CLI default output, unchanged during migration
```

| Data | SQLite | File |
| --- | --- | --- |
| Job state, timestamps, argv hash, outcome counts, paths | Yes | Job JSON kept during migration so the dashboard keeps working |
| Episode metrics used by filters | Optional index, filled from the report | Source of truth remains `report.json` until a version flag says otherwise |
| Domain samples | No, too wide | Inside the report |
| Model bytes, meshes | Hash in SQLite | Files |
| Logs | Path and byte size | `log.txt` |
| MuJoCo trajectory | No | Still absent. Adding it is a schema change, not a silent one |
| Manifest | Columns for seed, controller version, model hash | `manifest.json` |

Dual-write: new jobs write today's JSON and a SQLite row. Readers prefer JSON until the dashboard is switched. Old `reports/*.json` stay where they are. `load_data` in the dashboard already accepts both a flat episode table and `parameter_sweeps` (`_from_parameter_sweeps`, `dashboard/workspace.py` line 216). **VERIFIED** that both readers exist. A migration that only understands `episodes[]` will drop the OFAT reports described in `docs/data_contract.md`.

Content-address the robot copy later. Today every job copies the folder. That is simple and makes a job self-contained. Keep the copy until the Docker mount story is real.

---

## 13. CLI Implementation Readiness

There is no `roboai` executable. **NOT IMPLEMENTED.** Several commands already have a function or a `step3` flag. **PROPOSED** mapping:

| Command | Can call today | Missing | New interface |
| --- | --- | --- | --- |
| `roboai init` | `robot_package.build_package` | A project directory layout and a written config path convention | `init(model_path, task) -> profile_path` with no Streamlit |
| `roboai validate` | `robot_package.validate_profile`, `controller_policy.controller_is_trusted` | A single exit-code wrapper | `validate(profile) -> list[str]` |
| `roboai test` | `step3_batch_stress.py --mode quick` plus `--nominal-baseline` for the dashboard's Quick Test | The flag is not implied by `--mode quick`. A CLI that forgets it will perturb mass and joints | `test(profile, mode)` that sets baseline only for quick |
| `roboai stress` | Same script, scenario `default`, noise 0.03, jitter on. Dashboard settings live in `simulation_settings` (`dashboard/workspace.py` line 1161) | That function imports Streamlit with its module | Move `simulation_settings` out of the UI module |
| `roboai replay` | `replay.compare_reports` after a second `step3` run. Dashboard `enqueue_replay` (line 1569) copies the source job | No standalone "replay this report" command. Reset-only, not mid-episode | `replay(report, episode)` returning the current verdict dict |
| `roboai report` | `client_report.client_text`, `domain_randomization.analyze_report` | A printer that does not open Streamlit | `report(path) -> text` |
| `roboai regression` | `paired_compare.run_compare_files`, also `--compare` on step3 (lines 561–573) | No named baseline store. Comparison is "two files" | Keep the two-file command. A baseline registry is new |
| `roboai runner start` | `python -m job_queue` | No stop/cancel command. Status is "read the JSON files" | `runner.start / status / cancel` over `job_queue` |

`reproduce_command` (`dashboard/workspace.py` lines 567–601) already prints a `python step3_batch_stress.py ...` line. It does not add `--nominal-baseline`. A Quick Test reproduced from that string is not guaranteed to repeat the nominal baseline. **VERIFIED** by reading the function. Fixing that string is a behavior change and was not done in this audit.

---

## 14. Compatibility Risks

| Risk | What breaks | Prevention |
| --- | --- | --- |
| Report shape | `docs/data_contract.md` reports use `parameter_sweeps`. Newer reports use `episodes`, `domain`, `nominal_baseline` | Keep both readers in `load_data`. Add fields. Do not rename outcome strings |
| Replay of old jobs | `compare_reports` treats missing domain as `not_recorded` and can still return `exact` | Do not require `domain` on historical files. Keep `STATE_NOTE` |
| Job JSON | Dashboard and tests read `state`, `argv`, `config`, `report_path` | Dual-write SQLite. Leave the JSON files |
| `--mode quick` vs nominal baseline | Scripts and `test_experiment_metadata.py` run quick without `--nominal-baseline` and still expect jitter | Only the Quick Test command sets the flag. Do not infer it from `--mode quick` |
| Go2 and Panda numbers | Thresholds live in profile JSON and in tests | Do not regenerate profiles during the move |
| Domain status | Analysis bins `enabled` parameters. Unsupported impact must stay `enabled: false` | Preserve `status` and `enabled` together |
| Controller block | Tests expect uploaded Python to raise | Keep `controller_is_trusted` on the process runner |
| Global state in step3 | A library call that sets `NOMINAL_FRICTION` can leak into the next call in-process | Pass a `RunSpec` and reset globals in `finally`, or run the batch in a subprocess as today |
| Worker payload | A new field that is not copied in `_run_chunk` is silently ignored in child processes | One dataclass serialized into the payload |
| Manifest MuJoCo import | Comparing reports could start requiring a compiler if `model_settings` stays eager | Compare JSON without loading the model when settings are already stored |
| Dashboard import side effect | Moving functions without a re-export breaks `tests/test_simulation_testing.py`, which imports enqueue helpers from `dashboard.workspace` | Re-export the old names for one release |
| `step4` taxonomy | A rewrite of "failure classification" might mix `task_only` with the markdown categories | Leave `step4_ai_diagnose.py` on its current input until the OFAT report is explicitly versioned |
| Gitignored artifacts | CI on a clean tree will not see `reports/` or `queue/` | Tests that need historical files must carry fixtures, or the suite documents that those files are local |
| Pricing and episode bounds | `estimated_price` and `validate_episode_count` live in the UI module | Move them with the command builder so the CLI and UI cannot drift |

---

## 15. Proposed Target Repository Structure

**PROPOSED.** Names can change. Responsibilities should not be merged back together.

```text
core/
  contracts/          JobSpec, EpisodeResult, Command, Observation
  orchestration/      submit_test, simulation settings, argv builder
  testing/            tasks.py outcome rules
  randomization/      domain_randomization.py
  analysis/           investigation.py, client_report.py
  replay/             compare_reports, manifest
  regression/         paired_compare.py
runner/
  process/            today's job_queue.py and process_limits.py
  docker/             empty until the protocol is frozen
  workers/            the step3 child entry, still calling the current script at first
adapters/
  simulators/mujoco/  load, step, friction, impact, observation
  controllers/python/ make_controller plus the trust policy
  controllers/ros2/   not created until the port exists
cli/                  roboai commands, thin
storage/              SQLite index, artifact paths
dashboard/            app.py and render-only workspace
compat/               re-exports of step3_batch_stress and dashboard.workspace names
```

`step3_batch_stress.py` stays at the root as a shim that calls `runner/workers` until every test imports the new path. Deleting it is a later step.

---

## 16. Migration Roadmap

Each step is shippable only if `python -m unittest discover -s tests` stays green and a Go2 quick job plus a Panda reach job still produce the current outcome labels.

1. **Freeze the contract.** Write down job JSON, episode JSON, domain parameter names, and CLI flags. No moves. Add characterization tests only where a behavior is implied by the dashboard but not by `step3` itself (`--nominal-baseline` on Quick Test is the example).
2. **Extract pure modules' import paths.** Re-export `domain_randomization`, `tasks`, `replay`, `investigation`, `paired_compare`, `robot_profile`, `robot_package` from their new packages. Leave the old modules as wrappers.
3. **Move job construction out of Streamlit.** New module owns `simulation_settings`, `simulation_command`, `write_uploaded_profile`, `enqueue_stress_job`. `dashboard/workspace.py` imports those functions and only renders. This is the step that makes a CLI possible.
4. **Add `roboai test`, `stress`, `replay`, `report`, `runner start`.** They call step 3. No new physics.
5. **Introduce `RunSpec` inside `step3` without changing results.** Replace the scattered globals on the worker payload. Keep `simulate_episode` as the public function tests already call.
6. **Split the MuJoCo adapter from OFAT/grid/SVG code.** OFAT stays callable. The episode runner becomes the only path the queue uses.
7. **SQLite index, dual-write.** Readers still open `report.json`.
8. **Cancel, then Docker Runner for untrusted code.** Only then consider a Python upload switch. ROS 2 is a separate adapter on the same `act` port and waits until the observation and command records are versioned.

Do not start at step 8. The dashboard split in step 3 removes the main coupling. The `RunSpec` work in step 5 is what makes a second simulator or a Docker entrypoint safe.

---

## 17. Critical Decisions and Unresolved Questions

Decisions this audit recommends, still **PROPOSED**:

- Process Runner remains the default for trusted built-ins.
- Docker is the only future place for uploaded Python.
- JSON reports stay the source of truth through the first SQLite release.
- `--mode quick` does not mean nominal physics. Nominal physics stays an explicit flag.
- Replay stays reset-only until a versioned state snapshot exists. Do not claim trajectory identity.
- `tasks.outcome_case` remains the live classifier. `step4_ai_diagnose.py` remains an offline reader of the older sweep report.

Unresolved, and not answered by the code:

- ROS 2 distribution, whether the controller is a node the runner launches, and the topic/service names.
- Whether a missed ROS deadline holds the last command or fails the episode.
- Docker base image, MuJoCo license inside the image, and GPU access. Nothing in the repo discusses GPUs.
- One SQLite file per machine versus one file per project directory.
- Whether episode traces should be split out of `report.json` by default. They can make reports large; this audit did not measure a 1000-episode file.
- Multi-user isolation on a shared lab machine. The landing page states that jobs are not separated by user (`dashboard/app.py` lines 102–103).
- A regression baseline registry. Today regression means "compare two files".
- Whether velocity control is in the first adapter. The current actuators are position or torque as MuJoCo compiled them.

---

## Appendix: Claim check against the brief

| Brief statement | Audit result |
| --- | --- |
| Real MuJoCo runs, Go2 and Panda | **VERIFIED** in source and in tests that compile those models. Profiles: `configs/go2.json`, `configs/arm_reach.json` |
| Job queue and saved jobs | **VERIFIED**, `job_queue.py`, `queue/jobs/` |
| Quick, Stress, Custom | **VERIFIED** as dashboard modes over one `--mode quick` subprocess, with different flags (`simulation_settings`, line 1161) |
| Domain randomization, failure classes, investigation, reset replay, manifest | **VERIFIED** in the modules named above |
| Regression-related analysis | **PARTIALLY VERIFIED**: paired McNemar/Holm and one-parameter isolation exist. A regression suite with a stored baseline does not |
| Local Streamlit dashboard | **VERIFIED** |
| 165 tests | **VERIFIED** as a method count and as the 2026-12-04 suite result. Not re-run for this document |
| Uploaded Python controllers are not executed | **VERIFIED**, `controller_policy.py` |
| Process isolation is not a sandbox | **VERIFIED**, `process_limits.py` and `controller_policy.py` docstrings |
| No full authentication or user isolation | **VERIFIED**, `dashboard/app.py` lines 98–106 |
| No product CLI, no ROS 2 adapter, no Docker runner | **NOT IMPLEMENTED** |
| Replay does not restore the failure-time state | **VERIFIED**, `replay.py` lines 117–119 and 173 |
