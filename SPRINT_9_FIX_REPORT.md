# Sprint 9 — исправление двух дефектов

Дата: 2026-12-05.  
Исправлены только два дефекта из `SPRINT_9_VERIFICATION.md`. Архитектура, Sprint 10 и поведение успешного задания не менялись.

## Проблема 1. EOFError в `cmd_init`

Причина. Повторный `init` без `--force` спрашивает подтверждение через `input()`, если `sys.stdin.isatty()` истинен. На Windows устройство NUL — символьное, поэтому `isatty()` остаётся истинным и для `stdin=DEVNULL`. `input()` при конце потока поднимает `EOFError`. Исключение не перехватывалось: процесс завершался с кодом 1 и трассировкой. Файл при этом не перезаписывался, потому что запись стоит после вопроса.

Ответ `n` и пустой Enter уже возвращали код 2. Сломан был только конец stdin.

Исправление. `roboai/cli.py`, `_accept_overwrite`. `EOFError` перехватывается, печатается `Left the existing configuration in place.`, функция возвращает отказ, `cmd_init` возвращает 2. Трассировки нет. `--force` по-прежнему пишет файл без вопроса.

## Проблема 2. `log.txt` остаётся занят после таймаута

Причина. `job_queue._launch` открывает `log.txt` и отдаёт его как stdout задания. Дочерние процессы наследуют этот дескриптор: у настоящего прогона это воркеры `ProcessPoolExecutor` в `step3_batch_stress.py`. После таймаута `_kill_job` вызывал `process.kill()`. На Windows это `TerminateProcess` только для прямого процесса и сразу `return`, без `taskkill /T`. Родитель умирал, его дескриптор закрывался, а выжившие потомки держали `log.txt`. После возврата CLI переименование и удаление получали `WinError 32`.

Исправление. `job_queue.py`, `_kill_job`. На Windows для pid этого задания вызывается `taskkill /F /T`. Дерево ограничено pid задания: текущий процесс и чужие pid не передаются. Затем `process.wait`, `_close_log` закрывает дескриптор родителя, `_wait_for_log_release` ждёт до 2 с, пока файл можно переименовать. Сообщение об ошибке прежнее: `Stopped after Ns`.

Успешное задание по-прежнему не убивается. Когда его процесс сам завершился, очередь читает отчёт, закрывает лог и ставит `completed`.

`step3_batch_stress.py` не менялся.

## Изменённые файлы

- `roboai/cli.py` — отказ от перезаписи при EOF.
- `job_queue.py` — завершение дерева задания на Windows и закрытие `log.txt`.
- `tests/test_cli.py` — ответы N, Enter, пустой stdin, EOF и `--force`.
- `tests/test_sprint4.py` — таймаут, лог с живым потомком, успешное короткое задание.

## Результаты тестов

Целевые тесты: `python -m unittest tests.test_cli.InitValidateTest tests.test_sprint4.JobTimeoutTest tests.test_cli.JobCommandTest.test_wait_runs_mujoco_and_report_reads_the_job tests.test_cli.CliStartTest.test_step3_help_still_runs` — 15 тестов, OK, 5.491 с.

Полный набор: `python -m unittest discover -s tests` — 197 тестов, OK, 48.580 с. Было 191. Добавлено 6. Строка PD на месте: `cmd_gap=8.0000 seed=42000130 z 0.2421->0.2702 fail 0->1`.

| Проверка | Результат | Код |
| --- | --- | --- |
| Повторный `init`, ответ `n` | файл не изменён, без трассировки | 2 |
| Повторный `init`, пустой Enter | файл не изменён | 2 |
| Повторный `init`, stdin = DEVNULL (EOF при `isatty()`) | файл не изменён, в stderr нет `Traceback` и `EOFError` | 2 |
| Повторный `init`, пустая труба | файл не изменён, `Refusing to overwrite` | 2 |
| `init --force` при stdin = DEVNULL | файл заменён документом по умолчанию, вопроса нет | 0 |
| Таймаут задания, потомок держит stdout | состояние `failed`, потомок мёртв, `log.txt` сразу читается, переименовывается и удаляется | ошибка задания, `Stopped after 1s` |
| Короткое успешное задание | состояние `completed`, лог содержит `finished-ok` и сразу переименовывается | 0 у процесса задания |
| `roboai test --wait` на `tests/example.yaml` | реальный прогон, `State: completed`, отчёт читается по id | 0 |
| `python step3_batch_stress.py --help` | справка содержит `--nominal-baseline` | 0 |

## Регрессии

Полный набор зелёный. Успешный MuJoCo Quick из CLI завершается с кодом 0 и пишет отчёт. Успешное задание в очереди по-прежнему доходит до `completed`, его лог можно прочитать и удалить сразу. Старый `step3_batch_stress.py --help` работает. Пороги и строка PD не сдвинулись.

Полный набор по-прежнему оставляет `python -m job_queue` (в этом прогоне pid 14644) из-за replay и `ensure_runner`. Это не входило в два исправляемых дефекта. Процесс не останавливался.
