# Мониторинг качества кредитной модели

Учебный проект на датасете German Credit (`credit-g`): обучение CatBoost, симуляция дрифта, отчёт Evidently, fairness по полу и экспорт F1 в Prometheus.

## 1. Установка

Требуются Python 3.9+ и Docker с Docker Compose.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

## 2. Обучение и анализ

```bash
.venv/bin/python run_pipeline.py
```

Скрипт:

1. Загружает `credit-g` через `fetch_openml` и кэширует его в `data/`.
2. Кодирует положительный класс `good` как `1`, `bad` как `0`.
3. Выделяет 30% данных в тестовую выборку и обучает CatBoost на остальных данных.
4. Использует всю тестовую выборку как `reference`.
5. Создаёт `current` из тестовой выборки: прибавляет 5 лет к `age` и отбирает наблюдения так, чтобы доли `good` и `bad` стали по 50%. Метки существующих объектов не меняются.
6. Считает метрики качества, строит Evidently-отчёт и рассчитывает fairness.

Параметры можно изменить:

```bash
.venv/bin/python run_pipeline.py \
  --age-shift 5 \
  --positive-share 0.5 \
  --random-state 42
```

Результаты сохраняются в `artifacts/`:

- `model.cbm`, `model.json` — модель и описание признаков;
- `metrics.json` — качество, дрифт, fairness и сводка Evidently;
- `evidently_report.html` — интерактивный отчёт;
- `evidently_report.json` — машиночитаемый отчёт;
- `fairness.csv` — метрики по группам;
- `reference_predictions.csv`, `current_predictions.csv` — данные и прогнозы.

### Результаты контрольного запуска

При `random_state=42` получены следующие результаты:

| Показатель | reference | current |
|---|---:|---:|
| F1 (`good`) | 0.8333 | 0.7064 |
| Precision | 0.7906 | 0.6016 |
| Recall | 0.8810 | 0.8556 |
| ROC-AUC | 0.7846 | 0.7528 |
| Средний `age` | 35.88 | 40.52 |
| Доля `good` | 70% | 50% |

Evidently обнаружил дрифт столбцов `age` и `target`. Дрифт целевой переменной подтверждён Z-тестом с `p_value ≈ 0.0000118`. Порог общего дрифта установлен на 5% дрейфующих столбцов вместо стандартных 50%, поскольку в эксперименте намеренно изменены только два столбца.

Для fairness при переходе от `reference` к `current`:

- demographic parity difference увеличилась с `0.0135` до `0.0667`;
- F1 difference увеличилась с `0.0018` до `0.0287`;
- equal opportunity difference изменилась с `0.0340` до `0.0053`;
- разница FPR увеличилась с `0.0463` до `0.0813`.

На этих данных F1 снизился на `0.1269`, поэтому оба Prometheus-алерта фактически перешли в состояние `firing`. Полученные fairness-различия являются демонстрацией расчёта на небольшой выборке, а не статистическим доказательством наличия или отсутствия системной несправедливости.

## 3. Fairness

В `credit-g` нет отдельного признака `sex`, поэтому он извлекается из начала значений `personal_status` (`male` или `female`). Для каждой группы рассчитываются F1, precision, recall, selection rate, TPR и FPR.

В `metrics.json` также сохраняются:

- **demographic parity difference** — разница долей положительных прогнозов;
- **demographic parity ratio** — отношение минимальной и максимальной долей;
- **equal opportunity difference** — разница TPR;
- **equalized odds difference** — максимум из разницы TPR и разницы FPR;
- **F1 difference** — разница F1 между группами.

Разницы вычисляются как `max(group metric) - min(group metric)` и поэтому неотрицательны. При интерпретации нужно учитывать размеры групп.

## 4. Экспорт F1 и Prometheus

После запуска конвейера оставьте экспортёр работающим в отдельном терминале:

```bash
.venv/bin/python serve_metrics.py
```

Проверка endpoint:

```bash
curl http://127.0.0.1:8000/metrics
```

Экспортируются метрики:

- `credit_model_f1{dataset="reference"}`;
- `credit_model_f1{dataset="current"}`;
- `credit_model_f1_drop` — `reference F1 - current F1`;
- `credit_model_last_evaluation_timestamp_seconds`.

Экспортёр перечитывает `artifacts/metrics.json` каждые 5 секунд, поэтому после повторного запуска `run_pipeline.py` перезапускать его не нужно.

Запуск Prometheus:

```bash
docker compose up -d prometheus
```

Интерфейс Prometheus доступен по адресу <http://127.0.0.1:9090>. На странице **Status → Targets** должен появиться активный target `credit-model`.

## 5. Алерты

Правила находятся в `prometheus/alert_rules.yml`:

- `CreditModelLowF1` срабатывает, если `current F1 < 0.75` в течение минуты;
- `CreditModelF1Drop` срабатывает, если F1 упал более чем на `0.05` относительно `reference` в течение минуты.

Состояние правил можно посмотреть на странице **Alerts** в Prometheus. Если оба порога на реальных данных не нарушены, алерты остаются неактивными — это ожидаемое поведение, а не ошибка мониторинга.

Проверка конфигурации и гарантированная проверка срабатывания на искусственно низком F1:

```bash
docker compose exec prometheus promtool check config /etc/prometheus/prometheus.yml
docker compose exec prometheus promtool test rules /etc/prometheus/alert_rules.test.yml
```

Тест правил подаёт `current F1 = 0.70` и `reference F1 = 0.85` и проверяет переход обоих алертов в состояние `firing`.

Остановка Prometheus:

```bash
docker compose down
```

## Структура проекта

```text
run_pipeline.py                 # обучение и все расчёты
serve_metrics.py                # HTTP-экспортёр Prometheus
src/credit_monitoring/          # реализация этапов конвейера
prometheus/prometheus.yml       # scrape-конфигурация
prometheus/alert_rules.yml      # production-правила алертов
prometheus/alert_rules.test.yml # проверка срабатывания алертов
docker-compose.yml              # локальный Prometheus
```
