FROM python:3.12-slim
WORKDIR /app
ENV HF_HOME=/opt/hf
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt
# bake the encoder into the image so the container starts without internet
RUN python -c "from sentence_transformers import SentenceTransformer as S; S('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')"
COPY . .
RUN useradd -m app
EXPOSE 8000
USER app
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
