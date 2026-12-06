FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py config.py data_preprocessing.py disease_info.py model.py predict.py ./
COPY templates ./templates
COPY static ./static
COPY sample_test_images ./sample_test_images
COPY outputs/plant_disease_cnn_model.keras ./outputs/plant_disease_cnn_model.keras
COPY outputs/class_names.json ./outputs/class_names.json
COPY outputs/class_names.txt ./outputs/class_names.txt

RUN mkdir -p uploads && chmod 777 uploads

EXPOSE 7860

CMD ["sh", "-c", "gunicorn --bind 0.0.0.0:${PORT} --workers 1 --threads 4 --timeout 120 app:app"]
