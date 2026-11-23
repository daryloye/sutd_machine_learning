# Serving image: the API plus the trained models.
# Build after `make all` so that models/ is populated:
#   docker build -t student-support .
#   docker run -p 8000:8000 student-support
FROM python:3.13-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY configs configs
COPY src src
COPY models models
EXPOSE 8000
CMD ["uvicorn", "src.serve.app:app", "--host", "0.0.0.0", "--port", "8000"]
