# Sprint 10 — аудит перед реализацией

Дата: 2026-12-05.  
Новая система тестирования не создаётся. Кампания остаётся заданием `build_simulation_job` → `step3_batch_stress.py`. Сравнение остаётся `paired_compare.compare_runs`.

## Что уже есть

| Возможность | Существующая реализация | Чего не хватает | Файлы для изменения |
| --- | --- | --- | --- |
| Пакетный прогон | `step3_batch_stress.run_stress_batch_parallel`. При числе чанков больше одного используется `ProcessPoolExecutor`. Размер чанка `CHUNK_SIZE = 10`. CLI уже ставит это задание через `application/job_builder.py` `build_simulation_job` и `simulation_command` (`--mode quick` означает прогон батча без OFAT). Stress в `RunSpec`: 100–5000 эпизодов, шаг 100. | Нет примера `tests/stress.yaml`. Сводка CLI не показывает кампанию целиком. | `tests/stress.yaml`, `roboai/cli.py`, `README.md` |
| Несколько seed | Один `seed` в `RunSpec` и в проекте. Эпизод получает `episode_seed`: `seed * 1_000_003 + episode` (`step3_batch_stress.episode_seed`). | Отдельный список seed не нужен: детерминированная генерация уже есть. Новый параметр рандомизации не добавляется. | Без нового поля. Проверка в тестах. |
| Рандомизация | `test_friction`, `test_impact`, `test_noise`, `nominal_baseline`. Диапазоны уже в `domain_randomization` и `disturbance_plan`. Масса и суставы выключаются только `nominal_baseline`. | Новые диапазоны не добавляются. Для `simple_arm` внешний удар не поддерживается, поэтому пример стресса оставляет `test_impact: false`. | `tests/stress.yaml` |
| Результат эпизода | Полный словарь в `report["episodes"]`: `episode`, `seed`, `outcome` (`success` / `task_only` / `safety_only` / `both`), `task_success`, `safety_failure`, `fail_reason`, `domain`, физические поля. `stamp_report_episodes` копирует контроллер, робота и `job_id`. | Нет `episode_id`. Исключение внутри эпизода или чанка обрывает весь батч. | `step3_batch_stress.py` (`run_stress_batch`, `run_stress_batch_parallel`, `stamp_report_episodes`) |
| Агрегация | `summarize_episode_lists`, `task_report_counts`, `failure_rate`, Wilson CI, `fail_reasons`, min/max по трению и силе. | CLI не печатает completed, диапазоны метрик и кампанию из этих полей. | `roboai/cli.py`, новый вывод в `application/campaign_summary.py` |
| Классификация отказов | `outcome_case`, `fail_reason`, `client_report.client_summary`. | Сводка кампании должна показать те же счётчики, не новую схему. | `application/campaign_summary.py` |
| Доверительные интервалы | `wilson_ci` в отчёте и в `paired_compare`. | CLI compare должен сослаться на уже посчитанный тест, а не ввести новый порог. | `application/campaign_summary.py` |
| Сравнение двух запусков | `paired_compare.compare_runs`: общие seed, exact McNemar, Holm, `alpha = 0.05`. Вердикты `significant worsening`, `significant improvement`, `within noise`, `no shared seeds`. `domain_randomization.MIN_SAMPLE = 5` и текст `Evidence inconclusive`. `domain_randomization.compare_experiments` сравнивает частоты и средние метрик. `replay.compare_reports` сравнивает повтор одного отчёта. | Нет `roboai compare`. Нет статусов `IMPROVED` / `REGRESSION` / `INCONCLUSIVE` / `NO SIGNIFICANT CHANGE`. Нет явного предупреждения о разной модели или задаче. Нет списка новых и исчезнувших `fail_reason`. | `roboai/cli.py`, `application/campaign_summary.py`, `tests/test_sprint10.py` |

## Критерий регрессии, который уже есть в коде

Он не заменяется.

- Пары строятся по общему `seed`. Одна строка с тем же seed не создаёт вторую пару.
- Бинарный исход для McNemar — существующее поле `failed`.
- `mcnemar_exact_paired`, затем `holm_adjust` при `paired_compare.ALPHA = 0.05`.
- Значимое преобладание `0->1` — ухудшение. Значимое преобладание `1->0` — улучшение. Иначе `within noise`.
- Меньше `MIN_SAMPLE` (5) парных эпизодов — вывод о частоте не делается (`domain_randomization`).
- Один рассогласованный эпизод не проходит exact McNemar при 0.05, поэтому сам по себе не объявляется регрессией.

## Параллельность

Она уже настоящая: пул процессов в `run_stress_batch_parallel`, когда чанков больше одного. Новый пул не добавляется. Если в отчёте `n_workers` равен 1, прогон был последовательным, и отчёт спринта так и скажет.

## Что сознательно не делается

- Второй `RunSpec`, вторая очередь, ROS 2, Docker, облако, аутентификация.
- Новый список seed и новые диапазоны рандомизации.
- Подмена отсутствующих метрик нулями.
- Запись в `reports/batch_failures.json`, `reports/final_diagnosis.md`, `reports/outcome_thresholds.json`.
