FROM python:3.13-slim
WORKDIR /work
COPY . .
RUN pip install --no-cache-dir -r requirements-verified.txt && pip install --no-deps .
CMD ["python", "-m", "pytest", "-q"]
