FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY rag_utils.py app.py ./
COPY faiss_index ./faiss_index

EXPOSE 7860

CMD ["python", "app.py"]
