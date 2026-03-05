# Trading Bot — Phase 1–7 (Full Pipeline)

AI-бот для трейдинга: данные BingX → фичи → XGBoost → сигналы → Telegram.

## Что сделано

| Phase | Описание | Статус |
|-------|----------|--------|
| 1 | Data — PostgreSQL, BingX API, бэкфилл | ✅ |
| 2 | Features — EMA, RSI, MACD, ATR, MTF (1h+4h) | ✅ |
| 3 | ML — XGBoost, walk-forward, метрики, OpenAI | ✅ |
| 4 | Backtest — комиссии, слиппедж, funding, PF, DD | ✅ |
| 5 | Signal Engine — фильтры, risk module, position sizing | ✅ |
| 6 | Telegram — бот, форматирование, отправка в канал | ✅ |
| 7 | Paper Trading — бот крутится, собирает статистику | ✅ (запускай) |

## Быстрый старт (Docker)

### 1. Настрой `.env`

**Минимум:**
```
TELEGRAM_BOT_TOKEN=<токен от @BotFather>
TELEGRAM_CHAT_ID=<id чата или канала>
SYMBOLS=BTCUSDT,ETHUSDT,BNBUSDT
```

**Полный список переменных:**

| Переменная | Обязательно | Описание |
|------------|-------------|----------|
| `TELEGRAM_BOT_TOKEN` | да | Токен бота от @BotFather |
| `TELEGRAM_CHAT_ID` | да | ID чата/канала (несколько — через запятую) |
| `SYMBOLS` | нет | Монеты (по умолч.: BTCUSDT,ETHUSDT,...) |
| `DATABASE_URL` | нет | Локально — postgres. В Docker — уже в compose |
| `OPENAI_API_KEY` | нет | Для LLM-анализа сигналов и отчётов |
| `OPENAI_MODEL` | нет | gpt-4o-mini (по умолч.) |
| `DISABLE_SCALPING` | нет | 1 — отключить 1m (не шлёт сигналы скальпинга) |
| `ML_STRICT` | нет | 1 — строгая модель (меньше сигналов) |
| `ML_PROB_THRESHOLD` | нет | Порог ML (0.60 / 0.68 при ML_STRICT) |
| `ML_SEND_MIN_PROBA` | нет | Шлём только при proba ≥ (по умолч. 0.75) |
| `SKIP_LLM_TRAINING_ANALYSIS` | нет | 1 — пропустить LLM при обучении |
| `BINGX_API_KEY` | нет* | API ключ BingX (для demo trading) |
| `BINGX_SECRET_KEY` | нет* | Secret ключ BingX |
| `BINGX_DEMO_MODE` | нет | 1 — включить demo trading (ордера на VST) |

*\*Обязательно при `BINGX_DEMO_MODE=1`*

### Demo Trading (BingX VST)

При `BINGX_DEMO_MODE=1` бот автоматически выставляет ордера на BingX demo API (`open-api-vst.bingx.com`). Средства VST виртуальные, без реальных денег.

1. Зарегистрируйся на [bingx.com](https://bingx.com)
2. Переключись на **Demo / Simulation** в Perpetual Futures
3. Создай API ключ: Account → API Management → Create API (для Demo-счёта)
4. Добавь в `.env`:
   ```
   BINGX_API_KEY=твой_ключ
   BINGX_SECRET_KEY=твой_секрет
   BINGX_DEMO_MODE=1
   ```

Ограничение: ~150 ордеров в сутки на VST.

> `DATABASE_URL` в `docker-compose.yml` уже настроен на `postgres:5432` — не переопределяй в `.env`.

### 2. Поднять сервисы

```bash
docker compose up -d --build
```

При первом запуске, если моделей нет, бот сам запустит: backfill → build_features → train_model. Дождись завершения (логи в `docker compose logs -f app`).

### 3. Переобучение (LONG + SHORT)

Чтобы обучить модели и для LONG, и для SHORT:

```bash
docker compose exec app python scripts/train_model.py
```

Либо одноразово (когда `app` не запущен — используй `run`, не `exec`):

```bash
docker compose run --rm app python scripts/train_model.py
```

Чтобы пропустить долгий LLM-анализ отчёта:

```bash
docker compose run --rm app env SKIP_LLM_TRAINING_ANALYSIS=1 python scripts/train_model.py
```

**Строгая («злая») модель** — меньше сигналов, выше качество (рекомендуется при сливах на 1m):

```bash
docker compose run --rm app env ML_STRICT=1 python scripts/train_model.py
```

При `ML_STRICT=1`: порог 0.68, строже XGB (reg), уже RSI (35–65), выше ATR-фильтр.

**Отключить скальпинг (1m)** — бот не шлёт 1m сигналы, 1m остаётся в обучении и фичах:
```
DISABLE_SCALPING=1
```
Добавь в `.env`, затем **пересоздай контейнер**: `docker compose up -d --force-recreate`.

Модели пишутся в volume `models`, перезапуск бота не требуется.

### 4. Ручной пайплайн (если нужно с нуля)

```bash
# Бэкфилл
docker compose run --rm app python scripts/backfill.py

# Фичи
docker compose run --rm app python scripts/build_features.py

# Обучение (long + short)
docker compose run --rm app python scripts/train_model.py
```

### 5. Бэктест (по желанию)

```bash
docker compose run --rm app python scripts/run_backtest.py
```

### 6. Логи

```bash
# stdout/stderr
docker compose logs -f app

# файл (в volume botlogs)
docker compose exec app cat logs/bot.log
```

Бот по расписанию: обновляет свечи → считает фичи → ML (LONG + SHORT) → отправляет сигналы в Telegram (только proba ≥ 75%). В меню: **⏸ Bot OFF** — приостановить сканы, **🔔 Signals ON/OFF** — вкл/выкл приём сигналов в чате.

---

## Структура проекта

```
Bot/
├── config.py                # Все параметры: DB, ML, API, Telegram
├── db/
│   ├── schema.sql           # CREATE TABLE ohlcv
│   └── connection.py        # PostgreSQL: connect, upsert, load
├── bingx_client/
│   ├── client.py            # BingX Swap V2 klines (public, без ключей)
│   └── trade.py             # BingX order placement (demo/prod, API keys)
├── features/
│   ├── indicators.py        # EMA, RSI, MACD, ATR, структура
│   └── mtf.py               # MTF: 1h + 4h (backward merge, без lookahead)
├── ml/                      # Phase 3
│   ├── labeling.py          # Target: ATR-based TP/SL (RR 2:1)
│   ├── train.py             # XGBoost + walk-forward validation
│   ├── evaluate.py          # Метрики + feature importance
│   └── predict.py           # Инференс из сохранённой модели
├── backtest/                # Phase 4
│   ├── engine.py            # Бэктест (комиссии, слиппедж, funding)
│   └── report.py            # Отчёты: equity, DD, PF, Sharpe
├── signal_engine/           # Phase 5
│   ├── generator.py         # Генерация сигналов (ML + фильтры + risk)
│   ├── risk.py              # Risk module (1% per trade, max DD, max positions)
│   └── filters.py           # Фильтр флэта, RSI extreme, H4 bearish
├── llm/
│   └── analyst.py           # OpenAI: анализ сигналов и результатов
├── telegram_bot/            # Phase 6
│   ├── bot.py               # Отправка сообщений в Telegram
│   └── formatter.py         # Форматирование сигналов (HTML)
├── scripts/
│   ├── backfill.py          # Один раз: 2 года данных
│   ├── update_candles.py    # Обновить свечи
│   ├── build_features.py    # OHLCV → фичи → features.parquet
│   ├── train_model.py       # ML pipeline → models/*.joblib
│   ├── run_backtest.py      # Бэктест → отчёты
│   └── run_bot.py           # Основной цикл бота (Paper Trading)
├── models/                  # .joblib модели (в .gitignore)
├── data/                    # parquet, отчёты (в .gitignore)
├── docker-compose.yml
├── Dockerfile
├── requirements.txt
└── README.md
```

## Ключевые параметры (config.py)

| Параметр | Значение | Описание |
|----------|----------|----------|
| ML_TARGET_HORIZON | 12 | Свечей вперёд |
| ML_ATR_SL_MULT | 1.5 | SL = ATR × 1.5 |
| ML_ATR_TP_MULT | 3.0 | TP = ATR × 3.0 |
| ML_PROB_THRESHOLD | 0.55 | Порог ML вероятности |
| Commission | 0.04% | Taker fee per side |
| Slippage | 0.02% | Adverse fill |
| Funding | 0.01% / 8h | Futures funding rate |
| Max Risk/Trade | 1% | От капитала |
| Max Daily DD | 3% | Стоп торговли на день |
| Max Positions | 3 | Одновременно |

## Правила безопасности

- Секреты только в `.env` (в `.gitignore`)
- `models/` и `data/` в `.gitignore`
- Нет lookahead: фичи из прошлого, target из будущего
- Walk-forward: строго хронологический
- Нет deep learning — только XGBoost
- Paper Trading: реальные деньги НЕ используются
