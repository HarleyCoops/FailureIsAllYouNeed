FROM python:3.12-slim

WORKDIR /app

# Install the single runtime dependency (NumPy) at build time; zero network access at runtime.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY game.py policy.py app.py verify_offline.py ./
COPY weights/ ./weights/

ENV HOST=0.0.0.0
ENV PORT=7860
EXPOSE 7860

CMD ["python", "app.py"]
