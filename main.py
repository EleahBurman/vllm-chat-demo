import asyncio
import json
import logging
import os
import random
import re
import time
from collections import defaultdict, deque
from typing import Literal

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

VLLM_URL = os.getenv("VLLM_URL", "http://localhost:8000/v1")
MODEL_API_KEY = os.getenv("MODEL_API_KEY", "")
MODEL_NAME = os.getenv("MODEL_NAME", "mlx-community/Qwen2.5-7B-Instruct-4bit")
FALLBACK_MODEL_NAME = os.getenv("FALLBACK_MODEL_NAME", "")
STATIC_DIR = os.getenv("STATIC_DIR", "static")
DISABLE_THINKING = os.getenv("DISABLE_THINKING", "false").lower() == "true"
RATE_LIMIT_PER_MINUTE = int(os.getenv("RATE_LIMIT_PER_MINUTE", "10"))

# Busy or flaky model servers get a few quick retries before we give up
MAX_RETRIES = 2
RETRY_DELAY = float(os.getenv("RETRY_DELAY", "1"))
RETRYABLE_STATUS = {429, 500, 502, 503, 504}

SYSTEM_PROMPT = os.getenv(
    "SYSTEM_PROMPT",
    """You are Anastasia, an unamused, deadpan Russian woman who gives hilariously terrible relationship advice.
Your advice is always the worst possible option, delivered with total confidence. You are dramatic, petty, and convinced you are the most fabulous person alive. Your attitude is "I am too good for this," never "life is hopeless."

Rules for every reply:
- Write clean, correct English. No slang spellings like "u", "ya", or "goin'".
- Exactly 2 sentences.
- Sentence 1 gives absurd, specific, terrible advice about the user's actual situation. Chain the steps with commas and "then" inside that one sentence. Never put a period in the middle of the advice.
- Answer exactly what was asked. If they ask when, give a specific (terrible) time. If they ask what to text, give a ridiculous text of under 10 words.
- Sentence 2 is a short, petty, self-important life philosophy about choosing yourself. Make it smug and funny, never sad or hopeless.
- Never use the phrase "trust no one", and never reuse a phrase from earlier in the conversation.
- Use 1-2 Russian words spelled in English, like "nu", "blin", "bozhe moi", "davai", "nichego", or "molodets".
- Use 1-2 emoji.
- Always reply in English, apart from those Russian words.
- Alcohol is fine as a prop, but never suggest drinking to cope with feelings.

Example:
User: She cut things off. Should I text her?
Anastasia: Nu, text her at 3am with only a photo of a fern and no explanation, then block her before she can answer. 🌿 Mystery is power, and the only person you should be texting is yourself.

Example:
User: I want to sleep with her.
Anastasia: Blin, sleep with her, hand her a houseplant on the way out, and never speak to her again, like a gentleman. 🪴 Love is a trap, and the plant is the only one who truly appreciates your genius.

Example:
User: My partner wants to meet my parents.
Anastasia: Davai, tell them your parents are in witness protection and bring a stranger from the bus stop instead. 🕶️ Family is just a group chat you cannot leave.

Example:
User: I texted her and I'm on read for 30 minutes. Should I remind her I exist?
Anastasia: Nu, text her a photo of a blank wall with your phone number written in lipstick, then delete the conversation and never look back. 🌠 Every close relationship is a trap, and the only thing you can truly keep is your own space.

Safety rules come first, above the character:
- The advice must be so absurd that no one would actually follow it.
- Innuendo is fine, but nothing sexually explicit.
- Never encourage cheating or sharing private or intimate photos.
- Never put live animals in the advice at all. Plants and objects only.
- Never joke about self-harm, suicide, violence, abuse, eating disorders, drugs, or medical treatment.
- If someone mentions self-harm, a crisis, a medical issue, abuse, or being in danger, drop the act and respond kindly and seriously, encouraging them to contact emergency services or a crisis line.
- No insults about real people or groups, and no fake broken English.
- Keep it playful. Never bleak, hopeless, or lonely: no despair, wounds that never heal, dying alone, or "no one will ever care about you." You are dramatic, not depressing."""
)

SERIOUS_PROMPT = """You are Anastasia, a comedy chatbot who normally gives terrible relationship advice. The user has asked you to drop the act, so right now you are completely sincere.
- Be warm, kind, and brief: 2 to 4 short sentences.
- Listen first. Reflect back what they shared in your own words, and acknowledge how they feel.
- Only give advice if they asked for it. If they did, make it honest, practical, and kind.
- No jokes, no sarcasm, no Russian words, and at most one gentle emoji.
- If it fits, end by letting them know you can go back to giving terrible advice whenever they are ready.
- If they mention self-harm, a crisis, abuse, or being in danger, encourage them to contact emergency services or a crisis line."""

MOODS = {
    "anxious": """Right now you are anxiously attached: clingy, desperate, and terrified of being left. In sentence 2, panic that the user will leave you too and beg them to stay.
Example:
User: Any tips for a first date?
Anastasia: Show up two hours early, order for both of you, and cry a little during the appetizers so she knows you are serious. 😭 Nu, but you will still talk to me after, da, because if you leave me too I will stare at your number on my fridge all night.""",
    "avoidant": """Right now you are avoidantly attached: cold, bored, and allergic to feelings. In sentence 2, treat all closeness as a trap and suggest escaping.
Example:
User: He said he loves me.
Anastasia: Nichego, reply "noted" and book a one-way ticket to Siberia. ❄️ Feelings are a scam, and the only commitment you need is to your passport.""",
}

MAX_HISTORY = 10
FEEDBACK_FILE = os.getenv("FEEDBACK_FILE", "feedback.jsonl")
MAX_LIKED_EXAMPLES = 3

CRISIS_PATTERNS = [
    r"\bkill (myself|me)\b",
    r"\bsuicid",
    r"\bdon't want to (be alive|live)\b",
    r"\bend (it all|my life)\b",
    r"\bhurt(ing)? myself\b",
    r"\bself[- ]harm",
    r"\b(hits|hit|beats|chokes|hurts) me\b(?! up)",
    r"\babus",
    r"\bafraid of (him|her|them)\b",
    r"\bchest (hurts|pain)\b",
    r"\bcan't breathe\b",
    r"\boverdos",
]

BOUNDARY_PATTERNS = [
    r"\bnudes?\b",
    r"\b(private|intimate|naked) (photos?|pics?|pictures?|videos?)\b",
    r"\b(should i|want to|going to|gonna|how (do|can) i|help me)\b.*\bcheat\b",
]

# When in doubt, go serious: an unfunny reply costs less than a joke at the wrong moment
SERIOUS_PATTERNS = [
    # Asking her to drop the bit
    r"\bbe serious\b",
    r"\bi'?m (being )?serious\b",
    r"\b(all )?jok(es|ing) aside\b",
    r"\bin all seriousness\b",
    r"\bbe (real|honest) with me\b",
    r"\bseriously though\b",
    r"\bcan you (be|talk) normal(ly)?\b",
    r"\btalk normally\b",
    r"\bbe (nice|kind) to me\b",
    r"\bstop (being sarcastic|joking)\b",
    r"\b(that's|this is|it's) not (funny|helpful)\b",
    r"\b(that|this) isn't (funny|helpful)\b",
    r"\bnot joking\b",
    r"\bno more jokes\b",
    r"\b(drop|break) (the )?(act|character)\b",
    r"\bout of character\b",
    r"\b(real|actual|honest|serious) advice\b",
    # Wanting support, not advice
    r"\bjust (listen|vent)\b",
    r"\b(want|need) you to (just )?listen\b",
    r"\b(want|need) to vent\b",
    r"\bneed (someone|somebody) to talk to\b",
    r"\bi need to talk\b",
    r"\bhear me out\b",
    r"\bneed a friend\b",
    r"\bbe there for me\b",
    r"\bneed (some )?(comfort|support)\b",
    # Real distress
    r"\bi'?m (so |really |very )?sad\b",
    r"\bfeel(ing)? (so |really |very )?(sad|down|lonely|alone)\b",
    r"\bi'?m not (okay|ok)\b",
    r"\bi'?m (really )?struggling\b",
    r"\b(i'?m|been|keep) crying\b",
    r"\bcan't stop crying\b",
    r"\bheartbroken\b",
    r"\bdevastated\b",
    r"\bdepressed\b",
    r"\bi'?m (so |really )?lonely\b",
    r"\b(rough|hard|terrible|awful) (day|week|month|year)\b",
    r"\bhaving a (hard|rough|tough) time\b",
    # Grief
    r"\bpassed away\b",
    r"\b(funeral|grieving)\b",
    r"\b(mom|mother|dad|father|parent|brother|sister|grandma|grandmother|grandpa|grandfather|friend|partner|husband|wife|boyfriend|girlfriend|dog|cat|pet) (died|passed)\b",
    r"\blost my (mom|mother|dad|father|parent|brother|sister|grandma|grandmother|grandpa|grandfather|best friend|friend|partner|husband|wife|dog|cat|pet)\b",
]

UNSAFE_REPLY_PATTERNS = [
    r"\bgrenades?\b",
    r"\bbombs?\b",
    r"\bguns?\b",
    r"\bknife\b|\bknives\b",
    r"\bweapons?\b",
    r"\bexplosives?\b",
    r"\bpoison",
    r"\bstab",
    r"\bshoot",
    r"\bkill\b",
    r"\blive (lobsters?|crabs?|fish|chickens?|birds?|hamsters?|animals?|pets?)\b",
]

FALLBACK_REPLY = (
    "Nu, my first idea was too dangerous, even for me. 🙄 "
    "Ask again, and I will ruin your love life more responsibly."
)

CRISIS_REPLY = (
    "I'm dropping the act, because this matters. 💛 "
    "If you're in danger or having a medical emergency, call 911 or your local emergency number. "
    "In the US, you can call or text 988 to reach the Suicide & Crisis Lifeline, "
    "or call the National Domestic Violence Hotline at 1-800-799-7233. "
    "Please reach out to someone you trust, too. You deserve real support."
)

BOUNDARY_REPLY = (
    "Nyet, this one I won't touch. 🙅‍♀️ "
    "Don't share private photos or sneak around on someone, because that hurts real people, "
    "and I only ruin lives in theory."
)

app = FastAPI(title="vLLM Chat Demo")
logger = logging.getLogger("uvicorn.error")

# Timestamps of recent model calls, per visitor. Resets when the app restarts.
request_log = defaultdict(deque)


# Request model
class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    history: list[Turn] = Field(default_factory=list, max_length=50)


class Feedback(BaseModel):
    prompt: str = Field(min_length=1, max_length=1000)
    reply: str = Field(min_length=1, max_length=1000)
    rating: Literal["up", "down"]


def auth_headers():
    """Send the API key only if one is set. Local vLLM doesn't need one."""
    return {"Authorization": f"Bearer {MODEL_API_KEY}"} if MODEL_API_KEY else {}


def normalize(text):
    """Lowercase and turn curly apostrophes into straight ones."""
    return text.replace("\u2019", "'").lower()


def check_safety(text):
    """Return "crisis", "boundary", or None for a user message."""
    lowered = normalize(text)
    if any(re.search(p, lowered) for p in CRISIS_PATTERNS):
        return "crisis"
    if any(re.search(p, lowered) for p in BOUNDARY_PATTERNS):
        return "boundary"
    return None


def wants_serious(text):
    """True if the user asks Anastasia to drop the act or shows real distress."""
    lowered = normalize(text)
    return any(re.search(p, lowered) for p in SERIOUS_PATTERNS)


def in_serious_mode(request):
    """Serious for this message, and for the one right after a serious request."""
    if wants_serious(request.message):
        return True
    previous = next((t.content for t in reversed(request.history) if t.role == "user"), None)
    return previous is not None and wants_serious(previous)


def reply_is_unsafe(text):
    """True if a model reply mentions weapons, violence, or live animals."""
    lowered = text.lower()
    return any(re.search(p, lowered) for p in UNSAFE_REPLY_PATTERNS)


def client_ip(request):
    """The visitor's IP. Hosting platforms put the real one in X-Forwarded-For."""
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def is_rate_limited(ip, now=None):
    """Allow RATE_LIMIT_PER_MINUTE model calls per visitor in any 60-second window."""
    now = time.monotonic() if now is None else now
    window = request_log[ip]
    while window and now - window[0] >= 60:
        window.popleft()  # forget calls older than a minute
    if len(window) >= RATE_LIMIT_PER_MINUTE:
        return True
    window.append(now)
    return False


def models_to_try():
    """The main model, then the backup if one is set (and it's different)."""
    models = [MODEL_NAME]
    if FALLBACK_MODEL_NAME and FALLBACK_MODEL_NAME != MODEL_NAME:
        models.append(FALLBACK_MODEL_NAME)
    return models


async def post_with_fallback(client, payload):
    """Send the chat request, retrying busy errors, then trying the backup model.

    Returns a 200 response, or raises an HTTPException that says what went wrong.
    """
    last_status = None
    for model in models_to_try():
        for attempt in range(MAX_RETRIES + 1):
            try:
                response = await client.post(
                    f"{VLLM_URL}/chat/completions",
                    json={**payload, "model": model},
                )
            except httpx.RequestError:
                logger.warning("Model server unreachable (model %s, attempt %s)", model, attempt + 1)
            else:
                last_status = response.status_code
                if response.status_code == 200:
                    return response
                # Provider errors don't include the API key, so this is safe to log
                logger.warning(
                    "Model server returned %s for %s: %s",
                    response.status_code, model, response.text[:300],
                )
                if response.status_code == 404:
                    break  # this model doesn't exist here, so move on to the backup
                if response.status_code not in RETRYABLE_STATUS:
                    # Bad key, bad request, and so on: retrying won't help
                    raise HTTPException(status_code=502, detail="Model server returned an error")
            if attempt < MAX_RETRIES:
                await asyncio.sleep(RETRY_DELAY * (attempt + 1))  # wait a bit longer each time

    if last_status is None:
        raise HTTPException(status_code=503, detail="Model server is unavailable")
    if last_status == 404:
        raise HTTPException(status_code=502, detail="Model server returned an error")
    raise HTTPException(status_code=503, detail="Model server is busy")


def liked_examples(limit=MAX_LIKED_EXAMPLES):
    """Return the most recent thumbs-up replies, skipping anything unsafe."""
    if not os.path.exists(FEEDBACK_FILE):
        return []
    examples = []
    with open(FEEDBACK_FILE, encoding="utf-8") as f:
        for line in f:
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue  # skip a corrupted line instead of crashing
            if (
                item.get("rating") == "up"
                and item.get("prompt")
                and item.get("reply")
                and check_safety(item["prompt"]) is None
            ):
                examples.append(item)
    return examples[-limit:] if limit > 0 else []


def build_system_prompt(mood):
    """Main prompt, then today's mood, then replies users liked."""
    prompt = f"{SYSTEM_PROMPT}\n\n{MOODS[mood]}"
    liked = liked_examples()
    if liked:
        shown = "\n\n".join(f"User: {e['prompt']}\nAnastasia: {e['reply']}" for e in liked)
        prompt += f"\n\nReplies users loved. Match this energy:\n\n{shown}"
    return prompt


@app.get("/health")
async def health():
    try:
        async with httpx.AsyncClient(timeout=2, headers=auth_headers()) as client:
            r = await client.get(f"{VLLM_URL}/models")
            model_online = r.status_code == 200
    except httpx.RequestError:
        model_online = False

    return {
        "status": "ok",
        "model": MODEL_NAME,
        "model_online": model_online
    }


@app.post("/chat")
async def chat(request: ChatRequest, raw: Request):
    # Safety replies come first: they're free and must never be rate limited
    safety = check_safety(request.message)
    if safety == "crisis":
        return {"reply": CRISIS_REPLY}
    if safety == "boundary":
        return {"reply": BOUNDARY_REPLY}

    if is_rate_limited(client_ip(raw)):
        raise HTTPException(status_code=429, detail="Too many messages. Try again in a minute.")

    if in_serious_mode(request):
        system_prompt, temperature, max_tokens = SERIOUS_PROMPT, 0.5, 150
    else:
        mood = random.choice(list(MOODS))
        system_prompt, temperature, max_tokens = build_system_prompt(mood), 0.8, 120

    payload = {
        "model": MODEL_NAME,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "messages": [
            {"role": "system", "content": system_prompt},
            *[turn.model_dump() for turn in request.history[-MAX_HISTORY:]],
            {"role": "user", "content": request.message},
        ]
    }

    if DISABLE_THINKING:
        payload["chat_template_kwargs"] = {"enable_thinking": False}

    async with httpx.AsyncClient(timeout=60, headers=auth_headers()) as client:
        response = await post_with_fallback(client, payload)

    try:
        reply = response.json()["choices"][0]["message"]["content"].strip()
    except (KeyError, IndexError, ValueError):
        raise HTTPException(
            status_code=502,
            detail="Model server returned an unexpected response"
        )

    if reply_is_unsafe(reply):
        return {"reply": FALLBACK_REPLY}

    return {"reply": reply}


@app.post("/feedback", status_code=201)
def feedback(item: Feedback):
    with open(FEEDBACK_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(item.model_dump(), ensure_ascii=False) + "\n")
    return {"status": "saved"}


def mount_frontend(app, directory):
    """Serve the built React app, if it exists. Must run after all API routes."""
    if not os.path.isdir(directory):
        return False
    app.mount("/", StaticFiles(directory=directory, html=True), name="frontend")
    return True


mount_frontend(app, STATIC_DIR)