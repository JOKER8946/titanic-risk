FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONPATH=/app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
# Retrain inside the image so model.pkl is always written by the exact
# scikit-learn version that will later unpickle it. Removes any chance of
# a version-skew failure between the committed artifact and the container.
RUN python src/train.py
EXPOSE 8000 8501
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
