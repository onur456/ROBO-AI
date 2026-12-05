# Sprint 10 — Stress Testing и Regression Testing

Дата: 2026-12-05.

Кампания идёт через существующие `RunSpec`, `build_simulation_job` и `step3_batch_stress.py`. Сравнение идёт через существующие `paired_compare.compare_runs` и `domain_randomization`. Второй контур тестирования не добавлялся.

## 1. Что уже было

- Пакетный прогон MuJoCo, чанки по 10 эпизодов и `ProcessPoolExecutor`, когда чанков больше одного.
- Один seed запуска и детерминированный seed эпизода: `seed * 1_000_003 + episode`.
- Рандомизация трения, удара, шума, массы и суставов через уже существующие флаги.
- Запись каждого эпизода в `episodes` с `outcome` (`success`, `task_only`, `safety_only`, `both`), `fail_reason` и физическими полями.
- Агрегаты, Wilson 95% и `fail_reasons`.
- Exact McNemar по общим seed, Holm, `alpha = 0.05`. Меньше 5 эпизодов — `Evidence inconclusive` (`MIN_SAMPLE`).

## 2. Что добавлено

- `tests/stress.yaml`: stress, 100 эпизодов, `simple_arm`, pd, hold, трение и шум 0.03. Удар выключен, потому что у этой модели нет внешнего импульса.
- Сводка кампании в `roboai test` и `roboai report`. Для 100 и более эпизодов печатается заголовок `Robo AI Stress Test`. Числа берутся из сохранённого отчёта. Пустые метрики не заменяются нулями.
- `episode_id` вида `<job_id>:<episode>` на новых отчётах. Старые отчёты без этого поля читаются как раньше.
- Исключение одного эпизода или одного чанка сохраняет результаты остальных. У ошибочного эпизода есть `error` и seed, без выдуманных метрик.
- `roboai compare <baseline> <candidate>`.
- Статус:
  - меньше 5 общих seed или нет пар — `INCONCLUSIVE`;
  - Holm-значимое ухудшение (`significant worsening`, больше переходов `0->1`) — `REGRESSION`;
  - Holm-значимое улучшение — `IMPROVED`;
  - иначе `NO SIGNIFICANT CHANGE`.
- Разная модель, миссия или контроллер дают предупреждение, сравнение всё равно печатается.
- Новые и исчезнувшие `fail_reason`, абсолютная разница частот и средние физические метрики, если они есть в обоих отчётах.

Код выхода `compare`: 0, если оба отчёта прочитаны; 2, если запуск не найден или отчёт ещё не готов; 1, если JSON повреждён. `REGRESSION` — это статус в тексте, не код ошибки.

## 3. Изменённые файлы

- `step3_batch_stress.py` — изоляция сбоя эпизода и чанка, `episode_id`, поле `used_process_pool`.
- `application/campaign_summary.py` — текст кампании и регрессии.
- `roboai/cli.py` — сводка и команда `compare`.
- `tests/stress.yaml`
- `tests/test_sprint10.py`
- `README.md`
- `SPRINT_10_AUDIT.md`
- `SPRINT_10_REPORT.md`

## 4. Реальная кампания MuJoCo

`tests/stress.yaml`, simple arm, seed 42, MuJoCo 4.0.1.

| Эпизоды | Job | Workers | Chunks | Время | Task success | Safety failures | Outcome | Причина |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 100 | `95653c1b1ff8` | 10 | 10 | 5.28 с | 100/100 | 100/100 | `safety_only` 100 | `torque_saturation` 100 |
| 500 | `7877951e8717` | 12 | 50 | 22.04 с | 500/500 | 500/500 | `safety_only` 500 | `torque_saturation` 500 |

Оба задания `completed`. Первый seed эпизода `42000127`. `episode_id` первого эпизода сотой кампании: `95653c1b1ff8:1`. Пул процессов включён: 100 эпизодов дают 10 чанков. Это не последовательный прогон. Один чанк (10 эпизодов и меньше) по-прежнему считается в том же процессе.

Повтор двух прогонов Quick на 1 эпизод дал один и тот же seed и один и тот же `min_z`.

## 5. Regression comparison

Критерий записан в выводе команды и выше. Пороги не придумывались.

- Два одинаковых набора из 6 seed: `NO SIGNIFICANT CHANGE`.
- Все 6 общих seed перешли из успеха в отказ: `REGRESSION`, новый режим `fall`.
- Все 6 перешли из отказа в успех: `IMPROVED`, `stance_loss` исчез.
- Один эпизод: `INCONCLUSIVE`, даже когда этот эпизод ухудшился.
- Разная модель и миссия: предупреждение и `NO SIGNIFICANT CHANGE` на одинаковых исходах.
- Два реальных одноэпизодных прогона: `INCONCLUSIVE`.

## 6. Тесты

`python -m unittest discover -s tests` — 212 тестов, OK, 67.896 с. Было 197. Строка PD на месте: `cmd_gap=8.0000 seed=42000130 z 0.2421->0.2702 fail 0->1`.

В наборе есть реальные кампании на 1, 10 и 100 эпизодов MuJoCo. 500 эпизодов прогнаны отдельно, не на каждом запуске всего набора.

## 7. Что не реализовано

- Отдельный список seed. Остаётся формула `seed * 1_000_003 + episode`.
- Новые диапазоны рандомизации и новая физика.
- ROS 2, Docker, облако, аутентификация, распределённое исполнение.
- Запись частичного JSON, если процесс задания убит по таймауту. Сохраняются результаты, пока процесс жив и сбой ограничен эпизодом или чанком.

## 8. Ограничения

- Stress в `RunSpec` по-прежнему только 100–5000, шаг 100. 10 эпизодов идут как Quick или Custom.
- На `simple_arm` этот стресс даёт `torque_saturation` на каждом эпизоде: задача выполняется, критерий безопасности — нет. Это результат симулятора при включённых трении и шуме.
- `compare` читает поле `failed` так же, как `paired_compare`. Для старых эпизодов без `task_success` частота успеха задачи печатается как `not recorded`.
- Полный набор тестов по-прежнему может оставить `python -m job_queue` из replay. В этом прогоне это pid 15092. Он не останавливался.

## Проверка в PowerShell

Из корня репозитория:

```powershell
python -m roboai validate --config tests/stress.yaml
python -m roboai test --config tests/stress.yaml --queue-dir $env:TEMP\roboai-stress --wait
python -m roboai report <job-id> --queue-dir $env:TEMP\roboai-stress
python -m roboai compare <baseline-id-or-report.json> <candidate-id-or-report.json>
python -m unittest discover -s tests
python step3_batch_stress.py --help
```

Код `compare` равен 0 после успешного чтения обоих отчётов. Статус смотрите в строке `Regression status`.
