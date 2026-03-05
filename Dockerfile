FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY config.py .
COPY db ./db
COPY bingx_client ./bingx_client
COPY features ./features
COPY ml ./ml
COPY llm ./llm
COPY signal_engine ./signal_engine
COPY backtest ./backtest
COPY telegram_bot ./telegram_bot
COPY scripts ./scripts

CMD ["python", "scripts/run_bot.py"]
