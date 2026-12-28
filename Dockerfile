FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
RUN pip install --no-cache-dir fastapi==0.115.0 uvicorn==0.30.6 pydantic==2.9.2 httpx==0.27.2 pytest==8.3.3
COPY src ./src
COPY tests ./tests
COPY models ./models
COPY reports ./reports
