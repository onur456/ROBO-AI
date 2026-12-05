# Sprint 10 — дополнительная проверка

Дата: 2026-12-05. Код проекта не менялся. Исправления не вносились.

## Сводка

| Проверка | Результат |
| --- | --- |
| 1. `report` для `fb7067fd716e` читает сохранённый JSON | PASS |
| 2. `saturation_frac = 1.0` и `torque_saturation` на всех 100 эпизодах | FAIL |
| 3. Реальное сравнение двух разных прогонов MuJoCo | PASS |
| 4. `runner.log` и живой `python -m job_queue` после тестов | FAIL |

## 1. Отчёт задания — PASS

Команда:

```powershell
python -m roboai report fb7067fd716e --queue-dir "$env:TEMP\roboai-stress"
```

Код выхода 0. Файл: `C:\Users\HP\AppData\Local\Temp\roboai-stress\fb7067fd716e\report.json`. Состояние задания в `fb7067fd716e.json`: `completed`.

Текст CLI совпал с полями JSON:

| Строка CLI | Поле JSON | Значение |
| --- | --- | --- |
| Episodes: 100 | `n_episodes` и длина `episodes` | 100 |
| Task success: 100 | `n_task_success` | 100 |
| Safety failures: 100 | `n_safety_failure` | 100 |
| Outcome success: 0 | `n_success` | 0 |
| Outcome task failure only: 0 | `n_task_only` | 0 |
| Outcome safety failure only: 100 | `n_safety_only` | 100 |
| Outcome both: 0 | `n_both` | 0 |
| Failure rate: 1.0 | `failure_rate` | 1.0 |
| Task success rate: 1.0 | `task_success_rate` | 1.0 |
| Safety failure rate: 1.0 | `safety_failure_rate` | 1.0 |
| torque_saturation 100 | `fail_reasons` | `{"torque_saturation": 100}` |
| Controller: pd | `controller` | `pd` |
| Mission: hold | `mission` | `hold` |
| Completed: 100 | эпизоды без поля `error` | 100 |
| saturation_frac: min 1 max 1 | `episodes[].saturation_frac` | единственное значение 1.0 |

Все 100 эпизодов имеют `outcome = safety_only` и `fail_reason = torque_saturation`.

## 2. Стопроцентное safety failure — FAIL

Порог `saturation_frac_limit = 0.9` срабатывает по своей формуле. Насыщение при этом не является пределом момента мотора.

### Что записано в кампании

По всем 100 эпизодам `fb7067fd716e`:

- `saturation_frac` только 1.0.
- `max_abs_ctrl` только 0.0. Это команда после обрезки.
- `max_abs_ctrl_raw` от 4.34 до 14.51. Это выход PD до обрезки.
- `max_tau_over_limit` от 7.5e7 и выше.
- `ee_tracking_error` от 0.000113 до 0.0135, ниже предела 0.05, поэтому задача засчитывается.
- `impulse_mode` в профиле: `none`. Удар в этой кампании не прикладывался.

### Откуда берётся предел

`models/simple_arm.urdf` задаёт усилия шарниров `effort="30"` и `effort="20"` и углы шарниров. Приводов в URDF нет.

`step3_batch_stress.auto_inject_actuators` добавляет `<position ... kp="100"/>` без `ctrlrange` и без `forcerange`.

Загрузка этой модели даёт два привода, `joint1` и `joint2`:

- `ctrllimited = 0`
- `ctrlrange = [0, 0]`
- `forcelimited = 0`
- `forcerange = [0, 0]`
- `gear = [1, 0, 0, 0, 0, 0]`
- `gainprm0 = 100`, `biasprm = [0, -100, 0]`

`[0, 0]` здесь — пустое значение MuJoCo для выключенного ограничения, не предел в ноль.

### Как считается saturation_frac

`simulate_episode` на каждом шаге:

1. Берёт выход `JointPDController`: `kp * (q_target - q) - kd * v`.
2. Считает шаг насыщенным, если команда вне `actuator_ctrlrange` или обрезанная команда упирается в этот диапазон (`command_hits_limit`, затем `np.clip`).
3. `saturation_frac = sat_steps / n_steps`. При 1500 шагах и насыщении на каждом шаге это ровно 1.0.

`classify_episode_outcome` для `track_ee` ставит `torque_saturation`, когда `saturation_frac > saturation_frac_limit`. 1.0 > 0.9, поэтому класс верный относительно текущего правила. `ee_tracking_error` порог не переходит, поэтому причина не `ee_tracking_error`.

Деление для `max_tau_over_limit` использует `max(|gear| * |ctrlrange|, 1e-9)`. При диапазоне `[0, 0]` знаменатель равен 1e-9, и отношение становится 1e7–1e9. Это не измеренный момент относительно effort 30 Н·м и 20 Н·м.

### Номинальный режим

Отдельный Quick, `nominal_baseline: true`, шум 0, kp 40, 1 эпизод, job `e7f4c3a7f764`:

- `saturation_frac = 0.0`
- `max_abs_ctrl_raw = 0.0`
- `n_safety_failure = 0`
- `outcome = success`

В номинале рука стоит в цели, скорость нулевая, PD выдаёт ровно 0. Ноль не выходит за `[0, 0]`, шаг не считается насыщенным.

В стрессе `nominal_baseline` выключен и `sensor_noise_level` равен 0.03. Наблюдаемый угол шумит, PD каждый шаг выдаёт ненулевую команду. Любая такая команда лежит вне `[0, 0]`, обрезается до 0, и доля насыщения становится 1.0 на всех 100 эпизодах.

Контроллер `pd-1` считает ту же формулу, что и раньше. Ошибка не в пороге 0.9 и не в арифметике PD. Ошибка в том, что цикл считает пустой `ctrlrange` жёстким пределом и обрезает позиционный привод до нуля. Усилия из URDF в привод не переносятся.

### Предлагаемое изменение, не внесённое

Для привода с `ctrllimited = 0` не обрезать команду по `[0, 0]` и не считать такие шаги насыщением. Если для `simple_arm` нужен предел момента, брать `effort` шарнира из URDF в `forcerange`, а не подменять его нулевым `ctrlrange`. Порог 0.9 не менять.

## 3. Regression comparison — PASS

Два разных прогона. Один и тот же `tests/example.yaml`, одна модель, миссия `hold`, задача `track_ee`, seed 42. Единственное отличие конфигурации: kp.

| Роль | Эпизоды | kp | Job | Отчёт |
| --- | --- | --- | --- | --- |
| Baseline | 10 | 40 | `bde589d2e768` | `%TEMP%\roboai-sprint10-verify\base10\bde589d2e768\report.json` |
| Candidate | 10 | 10 | `a08c1a7daefb` | `%TEMP%\roboai-sprint10-verify\cand10\a08c1a7daefb\report.json` |
| Baseline, малая выборка | 1 | 40 | `fd37984e0827` | `%TEMP%\roboai-sprint10-verify\base1\fd37984e0827\report.json` |
| Candidate, малая выборка | 1 | 10 | `f790da0d615d` | `%TEMP%\roboai-sprint10-verify\cand1\f790da0d615d\report.json` |

Общие seed десятиэпизодной пары: `42000127` … `42000136`. Списки seed совпали. `model_sha256` обоих отчётов: `be76b8abd110b7fe8bdccef0f3eab227c2f0248e5430af577c2b51c999a6afe8`.

Команда:

```powershell
python -m roboai compare <baseline-report.json> <candidate-report.json>
```

Десять эпизодов, код 0:

- Paired seeds: 10
- 0→1: 0, 1→0: 0
- `compare_runs`: `p_mcnemar = 1.0`, `p_holm = 1.0`, `significant = false`, direction `within noise`
- Regression status: `NO SIGNIFICANT CHANGE`

Один эпизод, код 0:

- Paired seeds: 1
- тот же McNemar даёт `p_mcnemar = 1.0` и `p_holm = 1.0`
- Regression status: `INCONCLUSIVE`, потому что пар меньше `MIN_SAMPLE` (5)

kp 40 и kp 10 в номинале не сдвинули ни один бинарный исход: команда PD осталась 0, поэтому коэффициент не попал в привод. Отказ объявить регрессию здесь обоснован. Это не сравнение отчёта с самим собой.

Замечание к тексту, не к вердикту. CLI предупредил `Different robot models`, хотя хеш модели один. Сравниваются пути копий URDF внутри папок заданий. Хеш в предупреждении не используется. В тексте compare нет чисел `p_mcnemar` и `p_holm`; они есть в результате `paired_compare.compare_runs`, и статус строится по ним.

### Предлагаемое изменение, не внесённое

Сравнивать `model_sha256`, когда он есть в обоих отчётах, и не предупреждать о разных моделях при одинаковом хеше. Печатать `p_mcnemar` и `p_holm` в тексте `roboai compare`.

## 4. Процессы и runner.log — FAIL

Полный unittest ранее сообщил:

- `job_queue.py:218: ResourceWarning: unclosed file ... queue\runner.log`
- `subprocess 15092 is still running`

Источник: `enqueue_replay` вызывает `enqueue_record` без `start_runner=False`. Значение по умолчанию `True` вызывает `ensure_runner`. Эта функция открывает `queue\runner.log` на дозапись, запускает `python -m job_queue` и не закрывает дескриптор родителя. Объект `Popen` тоже не сохраняется и не ожидается.

`python -m job_queue` — задуманный постоянный runner очереди. Он крутит `serve()` и держит свой конец лога. Предупреждение unittest — отдельная утечка: родитель бросает и файл, и `Popen`.

Проверка сейчас:

- `queue\runner.pid` содержит 8968, процесс жив.
- Команда процесса: `python.exe -m job_queue`.
- Время старта: 2026-12-05 15:23:53.
- `os.replace` для `queue\runner.log` получил `WinError 32`. Файл занят этим процессом.

`roboai test --wait` runner не запускает: задание качается через `pump_once` в том же процессе. Утечка приходит из replay и из `ensure_runner`, не из ожидания кампании.

Процесс 8968 не останавливался.

### Предлагаемое изменение, не внесённое

После `Popen` закрывать родительский handle `runner.log`: дочерний процесс сохраняет унаследованный. В тесте replay передавать `start_runner=False` либо останавливать runner в `finally` этого теста. Постоянный runner для настоящей очереди оставить.

## Что не менялось

Пороги, формула PD, `RunSpec`, очередь и классификатор не редактировались. Sprint 11 не начинался.
