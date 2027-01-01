FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
RUN pip install --no-cache-dir fastapi==0.115.0 uvicorn==0.30.6 pydantic==2.9.2 httpx==0.27.2 pytest==8.3.3
RUN pip install --no-cache-dir mlflow-skinny==2.16.2
RUN for i in 1 2 3; do pip install --no-cache-dir --retries 10 --timeout 120 evidently==0.4.40 && exit 0; echo "tentative $i echouee"; sleep 5; done; exit 1
COPY src ./src
COPY tests ./tests
COPY models ./models
COPY reports ./reports
