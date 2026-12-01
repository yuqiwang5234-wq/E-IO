FROM python:3.11-slim
WORKDIR /app
COPY . .
RUN pip install --no-cache-dir numpy
ENV PORT=7860
EXPOSE 7860
CMD ["python", "-m", "eio", "serve", "--run", "models/PO-1max", "--host", "0.0.0.0"]
