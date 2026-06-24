FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY static ./static

EXPOSE 8000

# Runs the FastAPI tutor. On Alibaba Cloud, supply DASHSCOPE_API_KEY via the
# platform's environment/secret settings (ECS, Function Compute, or SAE).
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
