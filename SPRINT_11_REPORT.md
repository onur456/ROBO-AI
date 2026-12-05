# Sprint 11 — Simulation Integrity & Reliability

Порог `saturation_frac_limit = 0.9` не менялся. Формула PD `kp * (q_target - q) - kd * v` не менялась. Историческая строка контроллера на месте:

`cmd_gap=8.0000 seed=42000130 z 0.2421->0.2702 fail 0->1`

## Причины

`simple_arm.urdf` не содержит приводов. MuJoCo оставляет у вставленного position-привода `ctrllimited = 0` и `ctrlrange = [0, 0]`. Цикл эпизода принимал этот пустой диапазон за предел, обрезал любую ненулевую команду до нуля и делил момент на `1e-9`. Отсюда `saturation_frac = 1` и `max_tau_over_limit` порядка `1e7–1e9` на каждом стрессовом эпизоде.

Усилия `effort="30"` и `effort="20"` парсер URDF в привод не переносит.

`roboai compare` предупреждал о разных моделях по пути копии URDF в папке задания. `model_sha256` при этом совпадал. В тексте не было `p_mcnemar` и `p_holm`.

`ensure_runner` оставлял родительский handle `runner.log` открытым и терял объект `Popen`. Отсюда `ResourceWarning: unclosed file` и `subprocess is still running`, а на Windows файл оставался занят (`WinError 32`).

## Что изменено

| Файл | Изменение |
| --- | --- |
| `step3_batch_stress.py` | Предел команды действует только при `ctrllimited`. Предел силы действует только при `forcelimited`. Нулевой span не делится на epsilon. URDF `effort` записывается в `forcerange`. |
| `application/campaign_summary.py` | Предупреждение о модели только при разных `model_sha256`. В сравнении печатаются общие seed, `p_mcnemar` и `p_holm`. Неизвестный метрический предел печатается как `N/A`. |
| `job_queue.py` | Родитель закрывает свой handle лога после `Popen`. Дочерний handle остаётся у runner. Повторный вызов не создаёт второй процесс. Runner получает пути очереди через окружение. |
| `replay.py` | У отсутствующего файла модели нет списка соседних файлов. |
| `tests/test_sprint10.py` | Хеш модели и p-value в тексте сравнения. |
| `tests/test_sprint11.py` | Пределы, номинальный MuJoCo, negative/positive compare, жизненный цикл runner. |
| `tests/test_sprint4.py` | Replay не подменяет живой `runner.pid` и отпускает `log.txt` до удаления временной папки. |

Control saturation и force saturation хранятся раздельно: `control_saturation_frac` и `force_saturation_frac`. Поле `saturation_frac` повторяет control saturation, чтобы прежние прогоны Go2 с активным `ctrlrange` читались как раньше. Если флаг предела выключен, значение `null` и в отчёте строка `N/A`.

Классификация `torque_saturation` по-прежнему срабатывает при доле выше 0.9. Для руки это теперь доля шагов, на которых сила упёрлась в активный `forcerange`, а не в фиктивный `ctrlrange`.

## Реальные прогоны MuJoCo

Команда проверки: `python C:\Users\HP\AppData\Local\Temp\sprint11_verify.py`. Модель везде `models/simple_arm.urdf`, seed 42, `model_sha256` `be76b8abd110b7fe8bdccef0f3eab227c2f0248e5430af577c2b51c999a6afe8`.

| Прогон | Job | Эпизоды | Task | Safety | Причина | control | force_saturation_frac | max_tau_over_limit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Nominal, шум 0 | `872418b0461c` | 10 | 10 | 0 | нет | N/A | 0 | 0 |
| Stress, шум 0.03, трение | `5428fa445f4a` | 100 | 100 | 100 | `torque_saturation` | N/A | 0.998667–1 | 1 |
| Custom, трение, без шума | `b3c7e2207200` | 20 | 20 | 20 | `torque_saturation` | N/A | 0.997333–1 | 1 |

В номинале команда PD равна нулю, усилие не доходит до 30 Н·м и 20 Н·м, safety failure нет.

В stress и в прогоне с трением команда PD около 32–37. Это число попадает в position-привод с `kp="100"`. Сервопривод упирается в effort из URDF почти на каждом шаге. `max_tau_over_limit = 1` означает «на пределе», не деление на `1e-9`. Ошибка схвата остаётся ниже 0.05 (stress: 0.01399–0.02627), поэтому задача засчитывается, а safety — нет. Порог 0.9 эти отказы не создаёт: доля силы выше 0.99.

## Regression

Одинаковые условия: workflow quick, nominal, kp 40, kd 3, seed 42, 8 эпизодов, seed `42000127`–`42000134`.

Negative control, оба контроллера `pd`:

- Baseline `f636b5c36343`, candidate `00081ec6c84c`.
- Shared seeds: 8. `0->1` 0, `1->0` 0.
- `p_mcnemar=1`, `p_holm=1`, direction `within noise`.
- Статус: `NO SIGNIFICANT CHANGE`.
- Предупреждения о разных моделях нет: хеш один, пути копий разные.

Positive control, candidate `stance_shift` (сдвиг цели на 0.20 рад, команда PD ненулевая):

- Candidate `3560cd507a3d`.
- Shared seeds: 8. `0->1` 8, `1->0` 0.
- `p_mcnemar=0.0078125`, `p_holm=0.0078125`, direction `significant worsening`.
- Статус: `REGRESSION`.
- Новая причина: `ee_tracking_error` (0.0867 м при пределе 0.05 м).
- Предупреждение: разные контроллеры `pd` и `stance_shift`.

Пара из одного эпизода (`tests/example.yaml`, два отдельных задания) даёт `Shared seeds: 1` и `INCONCLUSIVE`.

## Тесты

`python -m unittest discover -s tests`

`Ran 221 tests in 103.359s` — `OK`.

До Sprint 11 было 212. Добавлены проверки пределов, номинального эпизода, двух реальных compare и runner.

## Ограничения

Go2 по-прежнему имеет `ctrllimited = 1` и реальный `ctrlrange`. Обрезка команды и `saturation_frac` для него сохранены. `forcelimited = 0`, поэтому отношение момента к `forcerange` для Go2 равно `N/A`. Старое отношение `|qfrc| / (|gear| * ctrlrange)` больше не подставляется вместо предела силы.

Стресс руки по-прежнему даёт 100/100 `torque_saturation`. Это упор в effort 30/20 Н·м, потому что выход PD записывается как цель position-привода. Формула PD и порог 0.9 для этого не переписывались.

Отдельная стресс-кампания Go2 в этом спринте не запускалась. Её покрытие — существующие тесты предела и строка `cmd_gap`.
