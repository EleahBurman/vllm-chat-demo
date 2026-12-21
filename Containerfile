FROM registry.access.redhat.com/ubi9/python-312
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY main.py .
ENV VLLM_URL=http://host.containers.internal:8000
EXPOSE 8080
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8080"]