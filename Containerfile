# Stage 1: build the React app
FROM registry.access.redhat.com/ubi9/nodejs-22 AS frontend
COPY --chown=1001:0 frontend/package*.json ./
RUN npm ci
COPY --chown=1001:0 frontend/ ./
RUN npm run build

# Stage 2: the API, which also serves the built frontend
FROM registry.access.redhat.com/ubi9/python-312
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY main.py .
COPY --from=frontend /opt/app-root/src/dist ./static
ENV VLLM_URL=http://host.containers.internal:8000/v1
EXPOSE 8080
CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-8080}"]