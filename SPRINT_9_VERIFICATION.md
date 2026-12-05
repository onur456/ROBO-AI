# Sprint 9 — независимая проверка CLI

Дата проверки: 2026-12-05.  
Репозиторий: `c:\Users\HP\Desktop\Robo AI mvp`.  
Код проекта во время проверки не изменялся. Исправления не вносились.

Общая оценка: **условно принято**. Команды `init`, `validate`, `test` и `report` выполняют заявленный сценарий на реальном MuJoCo. Один дефект обработки ошибки в `cmd_init` даёт неверный код выхода и трассировку. Старый вход `python step3_batch_stress.py` работает. Полный набор тестов: 191, OK, 65.190 с.

Браузер не использовался: Sprint 9 — консольный интерфейс.

## Сводка

| # | Проверка | Результат |
| --- | --- | --- |
| 1 | `init` создаёт `roboai.json` и не перезаписывает файл без `--force` | PASS |
| 2 | `validate` проверяет конфигурацию и не создаёт simulation job | PASS |
| 3 | `test` строит существующий RunSpec и вызывает `build_simulation_job` | PASS |
| 4 | `test` запускает настоящий MuJoCo | PASS |
| 5 | CLI ждёт завершения задания и обрабатывает ошибки задания | PASS |
| 6 | `report` читает сохранённый результат по job ID | PASS |
| 7 | `roboai.cmd` запускает тот же модуль, что и `python -m roboai` | PASS |
| 8 | CLI не импортирует Streamlit и не зависит от Dashboard | PASS |
| 9 | Коды выхода успешных и неуспешных операций | FAIL |
| 10 | `python step3_batch_stress.py` продолжает работать | PASS |
| 11 | Полная тестовая последовательность | PASS |

## 1. init — PASS

Файл и функция: `roboai/cli.py`, `cmd_init`.

Команды (временный каталог, `cwd` — корень репозитория):

- `python -m roboai init --dir <temp> --non-interactive` — код 0, stdout `Wrote <temp>\roboai.json`, файл создан.
- Повтор той же команды без `--force` — код 2, stderr `Refusing to overwrite <temp>\roboai.json. Pass --force to replace it.`, содержимое файла не изменилось.
- Повтор без флага и со stdin в виде пустой трубы — код 2, тот же текст отказа, файл не изменился.
- `--force --non-interactive` после файла-маркера `{"keep": true}` — код 0, маркер заменён документом по умолчанию (в тексте есть `simple_arm`).

Файл без `--force` не перезаписывается. Отдельный сбой приглашения на EOF описан в пункте 9 и в списке проблем.

## 2. validate — PASS

Файл и функции: `roboai/cli.py`, `cmd_validate` и `_checked`; проверка схемы — `application/project_config.py`, `validate_project`. `cmd_validate` печатает результат и возвращает код. Вызова `build_simulation_job` в этой команде нет.

Команды:

- `python -m roboai validate --config tests/example.yaml` — код 0. Stdout содержит предупреждение nominal baseline, `Valid`, `Workflow: quick`, `Controller: pd`, `Episodes: 1` и путь `models\simple_arm.urdf`. Каталог временных заданий после команды пуст. В `queue/jobs` репозитория новых JSON не появилось.
- Несуществующий путь конфигурации — код 2, stderr `Config file not found`.
- YAML с отсутствующей моделью — код 1, stderr `Model file not found: ...\models\missing-robot.urdf`.
- Пустой каталог и `PYTHONPATH` на репозиторий, без `--config` — код 2, stderr `No project config found. Run roboai init, or pass --config.`

## 3. test и Job Builder — PASS

Файл и функция CLI: `roboai/cli.py`, `cmd_test` (вызов `build_simulation_job(check.spec, start_runner=False)` после `_checked`).  
Преобразование документа: `application/project_config.py`, `project_to_run_spec`.  
Построитель: `application/job_builder.py`, `build_simulation_job`.

Команда: `python -m roboai test --config tests/example.yaml --no-wait --queue-dir <temp>`.  
Задание `e2c6355d255e`, состояние `queued`.

Сравнение с отдельным вызовом `project_to_run_spec(...).to_dict()` и `build_simulation_job(spec, start_runner=False)` в том же процессе:

- `config.run_spec` задания совпал со словарём RunSpec.
- Флаги argv совпали: `step3_batch_stress.py`, `--mode quick`, `--episodes 1`, `--scenario slip_only`, `--controller pd`, `--task hold`, `--sensor-noise 0.0`, `--seed 42`, `--nominal-baseline`, `--nominal-friction`.
- Рядом с заданием лежат копия робота и `profile.json`. Отчёт до ожидания отсутствовал.

Неверное значение `workflow: banana` вернуло код 1 (`Unknown simulation mode: banana`) до создания каталога заданий.

## 4. Настоящий MuJoCo — PASS

Файл и функции: `roboai/cli.py`, `cmd_test` и `_wait`. Исполнение — `step3_batch_stress.py` через очередь, не заглушка CLI.

Команда: `python -m roboai test --config tests/example.yaml --wait --queue-dir <temp>`.  
Задание `22b4170d6e21`, код 0. Stdout: `queued`, затем `running 0/1`, затем `completed`.

Сохранённый отчёт задания:

- `simulator`: `MuJoCo 4.0.1`
- `n_episodes`: 1
- `n_task_success`: 1
- `n_safety_failure`: 0
- seed эпизода: `42000127` (42 × 1_000_003 + 1)
- `elapsed_s` около 0.236
- в эпизоде есть `contact_friction`, `domain`, `ee_tracking_error`, `applied_lateral_force`

`log.txt` задания начинается с `URDF detected. Loading natively via MuJoCo parser.`

## 5. Ожидание и ошибки задания — PASS

Файл и функции: `roboai/cli.py`, `cmd_test` и `_wait` (цикл `job_queue.pump_once` до `completed` или `failed`, либо до предела `job_timeout_s() + 5`).

Успешное ожидание: задание `22b4170d6e21`, код 0, состояния в stdout менялись до `completed`.

Ошибка задания: stress на 100 эпизодов simple_arm при `ROBO_JOB_TIMEOUT_S=1`. Задание `0943cbfcc24c`. Stdout: `queued`, `running 0/100`, `failed`. Код 1. Stderr: `Stopped after 1s. Set ROBO_JOB_TIMEOUT_S to change the limit.` и `Job 0943cbfcc24c failed.`

Отдельный сбой `cmd_init` на EOF не относится к ожиданию задания и учтён в пункте 9.

## 6. report по сохранённым данным — PASS

Файл и функции: `roboai/cli.py`, `cmd_report`, `_report_job`, `format_report`.

- `python -m roboai report 22b4170d6e21 --queue-dir <temp>` — код 0. Напечатанные `n_episodes`, `n_task_success` и `n_safety_failure` совпали с JSON этого задания (`report_matches_file True`).
- `python -m roboai report reports/check_go2_walk_safety.json` — код 0. Числа совпали с этим файлом (`n_episodes` 12, `n_task_success` 12) и отличались от одноэпизодного задания (`reports_differ True`).
- `python -m roboai report missing-job-id` — код 2, stderr `No job or report found`.

## 7. roboai.cmd — PASS

Файл: `roboai.cmd`. Тело: `cd /d "%~dp0"` и `python -m roboai %*`.  
Точка входа модуля: `roboai/__main__.py` вызывает `roboai.cli.main`.

`cmd /c roboai.cmd --help` и `python -m roboai --help` дали одинаковый stdout (`equal True`). В обоих списках есть `init`, `validate`, `test`, `report`.

## 8. Нет зависимости CLI от Streamlit и Dashboard — PASS

Проверен импорт в отдельном процессе: `roboai.cli`, `application.project_config`, `application.job_builder`. Код 0. Модуль `streamlit` в `sys.modules` отсутствует. Имени `dashboard` среди загруженных модулей нет.

Поиск по `roboai/` и `application/project_config.py` не нашёл строк `streamlit` и `dashboard`.

Предупреждения Streamlit в полном наборе тестов идут из тестов Dashboard, не из запуска `python -m roboai`.

## 9. Коды выхода — FAIL

Файл и функции: `roboai/cli.py`, `main` и `cmd_init`.

Подтверждённые коды:

| Операция | Код |
| --- | --- |
| `init` нового файла | 0 |
| `init` повторно, `--non-interactive` или пустая труба | 2, файл на месте |
| `init --force` | 0, файл заменён |
| `validate` годного YAML | 0 |
| `validate` без конфигурации или с отсутствующим файлом | 2 |
| `validate` с отсутствующей моделью | 1 |
| `test` успешного Quick, 1 эпизод | 0 |
| `test` при `workflow: banana` | 1 |
| `test` при таймауте задания `0943cbfcc24c` | 1 |
| `report` существующего задания и исторического JSON | 0 |
| `report` неизвестного id | 2 |
| `python -m roboai` без подкоманды | 2 |

Дефект: повторный `init` без `--force` и без `--non-interactive`, stdin = `subprocess.DEVNULL`. На этой Windows `sys.stdin.isatty()` для устройства NUL возвращает истину, поэтому ветка отказа на строке 69 не выполняется. `input()` на строке 72 поднимает необработанный `EOFError`. Код процесса 1, в stderr полная трассировка. Файл при этом не перезаписан. Ожидаемый для отказа от перезаписи код — 2, как у `--non-interactive` и у настоящей трубы.

`KeyboardInterrupt` → 130 в `main` этой проверкой не вызывался.

## 10. Старый запуск step3 — PASS

Команда из корня репозитория:

`python step3_batch_stress.py --mode quick --config configs/go2.json --episodes 1 --scenario slip_only --controller pd --task hold --sensor-noise 0 --nominal-friction --seed 42 --report <temp>\step3_report.json`

Код 0. В отчёте `simulator` = `MuJoCo 4.0.1`, `n_episodes` = 1, один эпизод, `nominal_baseline` = false (флаг `--nominal-baseline` в эту команду не передавался). Хвост лога: `task_success=1/1`, `safety_failure=0/1`.

Полный набор тестов дополнительно напечатал неизменную строку PD: `cmd_gap=8.0000 seed=42000130 z 0.2421->0.2702 fail 0->1`.

## 11. Полная тестовая последовательность — PASS

Команда: `python -m unittest discover -s tests` из корня репозитория.  
Результат: `Ran 191 tests in 65.190s`, `OK`.

Во время прогона тест replay вызвал `job_queue.ensure_runner()` (`job_queue.py`, строка 218). Предупреждение: subprocess 4340 всё ещё выполняется, команда `python.exe -m job_queue`. На момент записи отчёта процесс 4340 жив. Это прежнее поведение `enqueue_record` при `start_runner=True`, не команда CLI из пунктов 1–6. Код очереди не менялся.

## Найденные проблемы

1. **Необработанный `EOFError` в `cmd_init`.** `roboai/cli.py`, строки 69–72. Если stdin похож на терминал и сразу заканчивается, отказ от перезаписи завершается трассировкой и кодом 1. Файл сохраняется. Путь `--non-interactive` и путь с настоящей трубой возвращают 2.
2. **Кратковременная блокировка `log.txt` после остановленного задания.** Задание `0943cbfcc24c`. CLI уже вернул код 1 и сообщение о таймауте. Удаление временного каталога сразу после выхода получило `WinError 32` на `jobs\0943cbfcc24c\log.txt`.
3. **После полного набора тестов остаётся `python -m job_queue`, pid 4340.** Источник — replay и `enqueue_record` со значением `start_runner=True` по умолчанию. На рабочую очередь репозитория этот процесс смотрит до остановки.

## Что этой проверкой не исполнялось

- Ответ `n` на живое приглашение `Overwrite? [y/N]` в настоящем терминале. Проверены `--non-interactive`, пустая труба и EOF на NUL.
- `roboai test --no-wait` без `--queue-dir`. Эта ветка вызывает `job_queue.ensure_runner()` для каталога `queue/jobs` репозитория. Чтобы не запускать второй исполнитель на рабочей очереди, команда не подавалась. Код ветки — `cmd_test`, строки 133–137.
- `KeyboardInterrupt` и код 130.
- Браузер и Dashboard.
