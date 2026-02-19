FROM python:3.12-slim

WORKDIR /app
COPY microflash.py benchmark.py demo_train.py ./
COPY tests/ tests/

RUN pip install --no-cache-dir torch triton pytest

CMD ["sh", "-c", "python -m pytest tests/ -v && echo '--- Benchmark ---' && python benchmark.py --seqlens 256 512 1024 && echo '--- Demo ---' && python demo_train.py"]
