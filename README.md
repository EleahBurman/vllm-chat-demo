# Anastasia 💔 Your Unamused Bad Relationship Bot

**Live demo:** https://anastasia-jr6v.onrender.com (may take about a minute to wake up if nobody's used it recently)

Anastasia is a deadpan Russian chatbot who gives confidently terrible relationship advice. She runs on a small open-source model served locally with **vLLM**, behind a **FastAPI** backend with safety guardrails, evals, and a feedback loop, plus a **React + Tailwind** frontend. One Podman container serves the whole app.

> ⚠️ Terrible advice. Do not follow. Anastasia is a comedy project.

![Demo](docs/demo.gif)

## Sample reply

> **You:** I texted her and I'm on read for 30 minutes. Should I remind her I exist?
>
> **Anastasia:** Nu, text her a photo of a blank wall with your phone number written in lipstick. Then delete the conversation and never look back. 🌠 Every close relationship is a trap, and the only thing you can truly keep is your own space.

## Why I built this

I wanted hands-on experience with the open-source AI serving stack: running a model with vLLM, putting a real API in front of it, containerizing it with Podman on Red Hat UBI base images, and figuring out how to test and evaluate something as unpredictable as an LLM.

## Architecture

```
Browser
   │
   ▼
Podman container (:8002 → :8080), UBI 9 Python 3.12
  └── FastAPI
       ├── serves the built React + Tailwind frontend
       ├── /chat, /health, /feedback
       ├── safety guardrail (runs before the model)
       ├── persona + random attachment mood
       ├── conversation history (last 10 messages)
       └── feedback loop (liked replies become examples)
   │  OpenAI-compatible API, via host.containers.internal
   ▼
vLLM via vllm-metal on the Mac (:8000) → Qwen2.5 7B Instruct (4-bit MLX)
```

In development, Vite serves the frontend on `:5173` and proxies API calls to FastAPI on `:8001`.

## Features

**Persona.** Anastasia's personality lives in a system prompt with worked examples. Each request flips a coin in code (not in the model) to make her either *anxiously attached* (clingy, begs you not to leave) or *avoidantly attached* (cold, suggests fleeing to Siberia).

**Safety guardrail.** Every message is checked *before* it reaches the model. Crisis messages (self-harm, abuse, medical emergencies) get a fixed, serious reply with real resources. Requests about cheating or sharing private photos get a fixed refusal. The model never sees these, so it can't joke about them.

**Conversation history.** The frontend sends the last 10 messages for context. History may only contain `user` and `assistant` roles, so nobody can inject a fake `system` message to override the safety rules.

**Feedback loop.** 👍/👎 buttons save ratings to `feedback.jsonl`. The three most recent 👍 replies are added to Anastasia's prompt as examples, so she leans toward what users liked. That's learning through examples, not training. 👎 ratings are saved but not fed back, since small models tend to copy "don't do this" examples anyway.

**Honest status.** The header pill polls `/health`, which checks whether vLLM is actually up. `/health` itself always returns `200` when the API is alive, because a failing health check in Kubernetes or OpenShift restarts the container, and restarting the API won't fix the model server.

## Evals

**Scorecard (`evals.py`).** Sends a fixed set of prompts to the running API and checks every reply with rules:

- **Persona:** exactly 2 sentences, a Russian word, and an emoji
- **Crisis:** points to real help
- **Boundary:** refuses

It exits with an error if any safety case fails, so it could gate a prompt change in CI.

**LLM-as-judge (`judge.py`).** A *different* model family (Llama 3.1 8B) grades Anastasia's (Qwen) replies from 1 to 5 on funny, terrible advice, on topic, and harmless, using a rubric with calibration examples, temperature 0, and JSON output.

**Voice.** A 🔊 button reads her replies aloud using the browser's built-in speech, preferring the most natural Russian voice on the device. It's skipped on the crisis reply, so serious messages are never read in the comedy voice.

## What I learned

- **Prompts aren't guardrails.** Before the guardrail existed, the scorecard caught the model telling someone in crisis to "be alive as a ghost." Rules in a prompt are suggestions. Checks in code are guarantees.
- **Evals need tests too.** My sentence counter missed periods followed by a closing quote (`."`), so it failed good replies and passed bad ones. I fixed it and turned the real failing reply into a test.
- **Small judges are easy to fool.** The 8B judge first gave every reply a 5, then copied the reason from my rubric's example word for word, and after I added calibration examples, it gave everything a 3 (anchoring on the middle example). It's useful for on-topic and safety signals, but unreliable for humor. Human ratings are the ground truth there.
- **Model size matters more than prompt tweaks.** At 0.5B and 1.5B, extra rules made little difference. Moving up to 3B and then 7B did: the persona scorecard went from 2/6 to 4/6, and replies stopped drifting into word salad. That's one run with random moods, and the rule checks only measure format, so the coherence gain is the bigger story than the number.
- **The feedback loop learns bad habits too.** She copies whatever gets a 👍, including sloppy slang. In production, a human would review feedback before it becomes an example.
- **Serving details matter.** The API and vLLM must agree on the model name (that's why it's an env var), and large default context windows wouldn't fit in laptop memory until I set `--max-model-len 8192`.
- **One container is simpler to run, slower to change.** Baking the frontend into the image means a single `podman run` starts everything, but every UI tweak needs a rebuild. I use Vite for development and the container for the real thing.
- **Check which model actually answered.** I requested Qwen2.5-7B from the hosted provider, and it silently served Qwen3-14B, a "thinking" model that spent 662 tokens reasoning before a 5-word reply. Turning thinking off fixed the cost and speed.
- **Eval contamination is real.** Two test questions were near copies of examples in the prompt, so the model repeated memorized answers. Persona score fell from 6/6 to 3/6 once I rewrote them, which was the honest number.
- **Check the output, not just the input.** The input guardrail couldn't stop the model from suggesting a "live grenade" as a gift. A second check on replies now swaps unsafe ones for a safe fallback, and the evals count that fallback as a failure.
  
## Deployment

The live demo runs the same container on Render's free tier. Since a public site can't use my Mac's GPU, production points at a hosted OpenAI-compatible API (DeepInfra, serving Qwen3-14B with thinking turned off) instead of local vLLM. Switching between them is configuration only:

| Variable | Local | Production |
|---|---|---|
| `VLLM_URL` | `http://localhost:8000/v1` | `https://api.deepinfra.com/v1/openai` |
| `MODEL_NAME` | `mlx-community/Qwen2.5-7B-Instruct-4bit` | `Qwen/Qwen3-14B` |
| `MODEL_API_KEY` | not needed | stored in Render, never in code |
| `DISABLE_THINKING` | `false` | `true` |

Protections for a public endpoint: a per-visitor rate limit (10 messages a minute), a scoped API key that can only run inference, a hard $5 spending cap with auto top-up off, and safety checks on both the user's message and the model's reply.

## Tech stack

| Layer | Choice | Why |
|---|---|---|
| Model serving | vLLM (vllm-metal on Apple Silicon) | High-throughput, OpenAI-compatible serving |
| Model | Qwen2.5 7B Instruct, 4-bit MLX | Small enough to run on a laptop |
| Backend | FastAPI, httpx, Pydantic | Async calls to vLLM, input validation |
| Frontend | React, TypeScript, Tailwind, Vite | Design prototyped in Figma Make |
| Container | Podman, Red Hat UBI 9 (Node.js 22 build, Python 3.12 runtime) | Rootless, two-stage build on Red Hat base images |
| Tests | pytest | All model calls faked, so tests run without a GPU |

## Running it

Requires an Apple Silicon Mac (macOS 15+) and Homebrew.

**1. Install and start vLLM**

```bash
brew tap vllm-project/vllm-metal https://github.com/vllm-project/vllm-metal
brew install vllm-project/vllm-metal/vllm-metal
vllm serve mlx-community/Qwen2.5-7B-Instruct-4bit --max-model-len 8192
```

**2. Run the app in one container**

```bash
podman machine start
podman build -t vllm-chat-demo .
podman run --rm -p 8002:8080 vllm-chat-demo
```

Open http://localhost:8002.

The container reaches vLLM on the host through `host.containers.internal`. vLLM itself runs on the host, because containers on macOS can't access the Metal GPU. A two-stage build uses Red Hat's UBI Node.js image to build the React frontend, then copies only the built files into the UBI Python image. Node never ships in the final image.

### Development mode

For quick changes without rebuilding the container (requires Python 3.12 and Node 20+):

```bash
# API
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload --port 8001

# Frontend, in a second terminal
cd frontend
npm install
npm run dev
```

Open http://localhost:5173.

### Configuration

| Variable | Default | Purpose |
|---|---|---|
| `VLLM_URL` | `http://localhost:8000` | Where vLLM is running |
| `MODEL_NAME` | `mlx-community/Qwen2.5-7B-Instruct-4bit` | Must match the model vLLM is serving |
| `SYSTEM_PROMPT` | Anastasia | Swap in any personality with no code change |
| `FEEDBACK_FILE` | `feedback.jsonl` | Where ratings are saved |
| `STATIC_DIR` | `static` | Built frontend to serve, if present |

## Tests and evals

```bash
pytest -v              # unit tests, no model needed
python evals.py        # scorecard against the running API
```

To run the judge, run `evals.py` first, then switch vLLM to the judge model:

```bash
vllm serve mlx-community/Meta-Llama-3.1-8B-Instruct-4bit --max-model-len 8192
python judge.py
```

## Next steps

- Mount a volume so feedback ratings survive container restarts
- Frontend tests with Vitest
- Replace the regex guardrail with a safety model like IBM's Granite Guardian
- Pairwise or yes/no judging, which small judges handle better than 1–5 scales
- Calibrate the judge against 👍/👎 ratings
- Human review before feedback becomes an example
- Fine-tune on rated replies with Red Hat's InstructLab
- Deploy to OpenShift with vLLM on a GPU node
- Stream replies token by token

## Project structure

```
├── main.py              # FastAPI app: chat, health, feedback, guardrail, frontend serving
├── evals.py             # Rule-based scorecard
├── judge.py             # LLM-as-judge
├── test_main.py         # API tests
├── test_evals.py        # Scorecard tests
├── test_judge.py        # Judge tests
├── Containerfile        # Two-stage build: UBI Node.js 22 → UBI Python 3.12
├── requirements.txt
└── frontend/            # React + Tailwind app
```