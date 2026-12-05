# Sprint 11 — проверка

Дата: 2026-12-05. Порог 0.9 и формула PD не менялись.

## Сводка

| Проверка | Результат |
| --- | --- |
| 1. Torque saturation: `ctrllimited`, `forcerange`, без деления на `1e-9` | PASS |
| 2. Nominal, stress и другой набор рандомизации на MuJoCo | PASS |
| 3. Negative и positive regression, p-value, хеш модели | PASS |
| 4. Жизненный цикл runner и `runner.log` на Windows | PASS |
| 5. Полный unittest | PASS |
| Отдельная стресс-кампания Go2 | NOT VERIFIED |

## 1. Пределы момента — PASS

`models/simple_arm.urdf`: joint1 effort 30, joint2 effort 20. После `load_robot_model`:

- `ctrllimited = 0`, `ctrlrange = [0, 0]`
- `forcelimited = 1`, `forcerange = [-30, 30]` и `[-20, 20]`

Go2: `ctrllimited = {1}`, `ctrlrange` первого привода `[-23.7, 23.7]`, `forcelimited = {0}`.

Команды unittest:

```powershell
python -m unittest tests.test_sprint11.ActuatorLimitTest tests.test_sprint11.NominalArmLimitTest -v
```

Результат: `OK`. Покрыты `ctrllimited = 0`, `ctrllimited = 1`, отсутствующий диапазон, нулевой активный диапазон и отказ делить 5 на `1e-9`.

Номинальный эпизод `tests/example.yaml`: `control_limit = n/a`, `saturation_frac = null`, `force_saturation_frac < 0.9`, `max_tau_over_limit < 10`, `safety_failure = false`, `task_success = true`.

## 2. Кампании MuJoCo — PASS

```powershell
python C:\Users\HP\AppData\Local\Temp\sprint11_verify.py
```

Код выхода 0.

Nominal, 10 эпизодов, job `872418b0461c`: task 10/10, safety 0/10, force saturation 0, `max_tau_over_limit` 0. Ложного `torque_saturation` нет.

Stress, `tests/stress.yaml`, 100 эпизодов, job `5428fa445f4a`: task 100/100, safety 100/100, причина `torque_saturation`. Control saturation `N/A`. `force_saturation_frac` 0.998667–1. `max_tau_over_limit` 1–1. Значений больше 1000 нет. Ошибка схвата 0.01399–0.02627, ниже 0.05. Команда до и после обрезки совпадает (32.71–37.29): фиктивный `ctrlrange` больше не режет команду.

Custom, 20 эпизодов, трение включено, шум выключен, `nominal_baseline` выключен, job `b3c7e2207200`: task 20/20, safety 20/20, та же сила на пределе (`max_tau_over_limit` 1). Дрожание шарниров само по себе выводит PD в зону, где position-привод упирается в effort.

Каждый эпизод сохранён: у всех трёх отчётов `n_episodes` равен длине `episodes`. Порог 0.9 не менялся. Отказы stress не удалялись: доля силы выше 0.9, класс `torque_saturation` следует из этого правила.

## 3. Regression — PASS

Те же модель, задача `hold` / `track_ee` и seed 42. Изменение positive control — встроенный контроллер `stance_shift` вместо `pd`. Сравнение kp 40 и kp 10 не использовалось.

```powershell
python -m roboai compare <baseline-report.json> <candidate-report.json>
```

Negative, jobs `f636b5c36343` и `00081ec6c84c`, код 0:

- Shared seeds: 8
- `0->1` 0, `1->0` 0
- `p_mcnemar=1`, `p_holm=1`, `within noise`
- `NO SIGNIFICANT CHANGE`
- строки `Different robot models` нет

Positive, candidate `3560cd507a3d`, код 0:

- Shared seeds: 8
- `0->1` 8, `1->0` 0
- `p_mcnemar=0.0078125`, `p_holm=0.0078125`, `significant worsening`
- `REGRESSION`
- новая причина `ee_tracking_error`
- предупреждение только о контроллерах: `pd` и `stance_shift`

Один эпизод против одного эпизода: `Shared seeds: 1`, статус `INCONCLUSIVE`. Это же проверяет `tests.test_sprint11.RealRegressionControlTest` (`OK`, 30.9 с вместе с тестом runner).

## 4. Runner — PASS

```powershell
python -W error::ResourceWarning -m unittest tests.test_sprint11.RunnerLifecycleTest -v
```

Результат: `OK`. `ResourceWarning` на subprocess и на файл не возник.

Проверено на временной очереди, не на pid 8968:

- `enqueue_record` запускает один `python -m job_queue`
- повторный `ensure_runner` и `enqueue_replay` оставляют тот же pid
- пока процесс жив, `os.replace(runner.log)` получает `OSError`
- после `taskkill` этого pid файл переименовывается
- следующий `ensure_runner` создаёт новый pid и новый лог

Родитель закрывает handle в `finally` после `Popen`. Дочерний процесс до остановки держит лог сам.

Полный `unittest discover` после этого не напечатал `unclosed file` и `subprocess is still running`.

## 5. Полный набор тестов — PASS

```powershell
python -m unittest discover -s tests
```

`Ran 221 tests in 103.359s` — `OK`.

Строка контроллера в выводе:

`cmd_gap=8.0000 seed=42000130 z 0.2421->0.2702 fail 0->1 raw 12.1842->12.3782 delay_z=0.2039 hold_z=0.1992 bias_z=0.2215 noise_raw=13.7940 clip_sat 0.997/1.000`

## Не проверено

Отдельная кампания Go2 на десятках эпизодов с новым полем силы не запускалась. Для Go2 подтверждены только флаги приводов, тест `tests.test_torque_limit` внутри полного набора и строка `cmd_gap`.

## Что сознательно не делалось

Порог 0.9 не сдвигался. Выход PD не переписывался в цель position-привода и не заменялся на motor-привод. Пока команда PD порядка десятков радиан подаётся в position-привод с `kp=100`, стресс руки будет упираться в effort 30 Н·м и 20 Н·м.
