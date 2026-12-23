FROM python:3.12-slim

WORKDIR /app

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    THREADS=4 \
    PORT=8000

# Bibliotecas que o llama-server (binario Linux) usa para rodar.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates libgomp1 libcurl4 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
# Baixa o llama-server e o arquivo GGUF da base uma vez, durante o build.
RUN python -c "from llm import download_llama, download_gguf; download_llama(); download_gguf()" \
    && python -c "import biblioteca; biblioteca.baixar_livros()"

# O Render injeta a variavel PORT; o server.py usa a porta que receber.
CMD ["python", "server.py"]
