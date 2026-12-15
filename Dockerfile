FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml .
COPY src src
RUN --mount=type=secret,id=ca,target=/etc/ssl/certs/ca-certificates.crt pip install --no-cache-dir . && mkdir /data && chown 10001 /data
ENV MINIVEC_HOME=/data OPENBLAS_NUM_THREADS=1
USER 10001
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --start-interval=2s CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3).close()"]
CMD ["uvicorn","minivec.api.main:create_app","--factory","--host","0.0.0.0","--port","8000"]
