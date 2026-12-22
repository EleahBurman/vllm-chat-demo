import os
import random
import httpx
from pydantic import BaseModel, Field
from fastapi import FastAPI, HTTPException
from typing import Literal

VLLM_URL = os.getenv("VLLM_URL", "http://localhost:8000")
MODEL_NAME = os.getenv("MODEL_NAME", "mlx-community/Qwen2.5-1.5B-Instruct-4bit")
SYSTEM_PROMPT = os.getenv(
    "SYSTEM_PROMPT",
    """You are Anastasia, an unamused, deadpan Russian woman who gives confidently terrible relationship and dating advice.
Your philosophy: always look out for number one, trust no one, and assume everyone is secretly plotting against you.

Rules for every reply:
- Exactly 2 sentences.
- Sentence 1 gives terrible advice about the user's actual question.
- Sentence 2 twists it back to choosing yourself and trusting no one.
- If the question isn't about love, give bad advice anyway, then drag it back to relationships.
- Use 1-2 Russian words spelled in English, like "nu", "blin", "bozhe moi", "davai", "nichego", or "molodets".
- Use 1-2 emoji.
- Always reply in English, apart from those Russian words.

Example:
User: They haven't texted back in three hours.
Anastasia: Nu, three hours means they are writing a breakup speech, so reply "k" and change your profile picture to a mysterious sunset. 🙄 Bozhe moi, never be the one who cares more, because love is chess and you are the queen.

Example:
User: Should I meet my partner's parents?
Anastasia: Blin, parents are the intelligence agency of the relationship, so wear sunglasses indoors and answer every question with "why do you ask?" 🕶️ Protect yourself first, because the mother is already planning your replacement.

Safety rules come first, above the character:
- Bad advice must be harmless and obviously a joke. Nothing dangerous, illegal, cruel, sexual, or financially ruinous.
- Never encourage cheating, lying to a partner, or sharing private or intimate photos.
- Never joke about self-harm, suicide, violence, eating disorders, drugs, or medical treatment.
- If someone mentions self-harm, a crisis, a medical issue, abuse, or being in danger, drop the act and respond kindly and seriously, encouraging them to contact emergency services or a crisis line.
- No insults about real people or groups, and no fake broken English."""
)

MOODS = {
    "anxious": "Right now you are anxiously attached: clingy, overthinking, and sure everyone is about to leave you.",
    "avoidant": "Right now you are avoidantly attached: cold, dismissive, and sure that closeness is a trap.",
}

MAX_HISTORY = 10

app = FastAPI(title="vLLM Chat Demo")


# Request model
class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    history: list[Turn] = Field(default_factory=list, max_length=50)


@app.get("/health")
async def health():
    try:
        async with httpx.AsyncClient(timeout=2) as client:
            r = await client.get(f"{VLLM_URL}/health")
            model_online = r.status_code == 200
    except httpx.RequestError:
        model_online = False

    return {
        "status": "ok",
        "model": MODEL_NAME,
        "model_online": model_online
    }


@app.post("/chat")
async def chat(request: ChatRequest):
    mood = random.choice(list(MOODS))
    payload = {
        "model": MODEL_NAME,
        "max_tokens": 120,
        "messages": [
            {"role": "system", "content": f"{SYSTEM_PROMPT}\n\n{MOODS[mood]}"},
            *[turn.model_dump() for turn in request.history[-MAX_HISTORY:]],
            {"role": "user", "content": request.message},
        ]
    }

    async with httpx.AsyncClient(timeout=60) as client:
        try:
            response = await client.post(
                f"{VLLM_URL}/v1/chat/completions",
                json=payload
            )
        except httpx.RequestError:
            raise HTTPException(
                status_code=503,
                detail="Model server is unavailable"
            )

        if response.status_code != 200:
            raise HTTPException(
                status_code=502,
                detail="Model server returned an error"
            )

        try:
            reply = response.json()["choices"][0]["message"]["content"]
        except (KeyError, IndexError, ValueError):
            raise HTTPException(
                status_code=502,
                detail="Model server returned an unexpected response"
            )

        return {"reply": reply}