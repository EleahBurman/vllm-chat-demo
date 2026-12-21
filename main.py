
import os
import httpx
from pydantic import BaseModel
from fastapi import FastAPI

VLLM_URL = os.getenv("VLLM_URL", "http://localhost:8000")
MODEL_NAME = os.getenv("MODEL_NAME", "mlx-community/Qwen2.5-0.5B-Instruct-4bit")

app = FastAPI(title="vLLM Chat Demo")


# Request model
class ChatRequest(BaseModel):
    message: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat")
async def chat(request: ChatRequest):
    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "user", "content": request.message}
        ]
    }

    async with httpx.AsyncClient(timeout=60) as client:
        response = await client.post(
            f"{VLLM_URL}/v1/chat/completions",
            json=payload
        )

        reply = response.json()["choices"][0]["message"]["content"]
        return {"reply": reply}
