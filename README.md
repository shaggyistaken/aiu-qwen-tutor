# 🧠 AI Understanding Tutor

**A Qwen-powered AI-literacy tutor with persistent memory.**
Built by [AI Understanding](https://aiunderstanding.org), a US 501(c)(3) nonprofit, for the **Qwen Cloud Global AI Hackathon — Track 1: MemoryAgent**.

A normal chatbot forgets you the moment you close the tab. This tutor doesn't. It builds a durable, per-learner memory — remembering your goals, your level, the concepts you've mastered, and the misconceptions worth revisiting — so it teaches *you* better every session.

---

## Why it fits Track 1 (MemoryAgent)

| Track requirement | How this project does it |
|---|---|
| **Efficient memory storage & retrieval** | Durable facts are stored as embedded *memory cards*; retrieval scores them by semantic relevance × time-decayed strength and returns only the top-k. |
| **Timely forgetting of outdated info** | Each card's strength decays on an exponential half-life and is boosted on recall; cards below a threshold are pruned, and newer preferences supersede contradicting older ones. |
| **Recalling critical memories in a limited context window** | Only the top-k most relevant cards (not the whole history) are injected into the prompt, so context stays small no matter how long the learner's history grows. |

---

## Architecture

![Architecture](docs/architecture.png)

```
Browser (chat UI + live memory panel)
        │  HTTP / JSON
        ▼
FastAPI backend  ──────────────►  Alibaba Cloud Model Studio (DashScope)
  • tutor loop                      • Qwen chat model      (qwen-plus)
  • memory layer (recall/forget)    • Qwen embedding model (text-embedding-v3)
        │
        ▼
SQLite (durable memory cards + messages)
```

All language reasoning and all embeddings run on **Qwen models hosted on Alibaba Cloud**. See the integration in [`app/qwen_client.py`](app/qwen_client.py) — the single Alibaba Cloud touch-point.

## ☁️ Proof of Alibaba Cloud deployment

The file [`app/qwen_client.py`](app/qwen_client.py) is the demonstrable use of Alibaba Cloud services and APIs: it constructs an OpenAI-compatible client with `base_url` set to Alibaba Cloud Model Studio (`*.aliyuncs.com/compatible-mode/v1`) and routes every chat completion (`qwen-plus`) and every embedding (`text-embedding-v3`) through it.

---

## Run locally

```bash
git clone <your-repo-url>
cd aiu-qwen-tutor
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env        # then paste your DASHSCOPE_API_KEY into .env
uvicorn app.main:app --reload
```

Open <http://localhost:8000>. Ask a question, tell it your level, then reload the page or come back later — the right-hand panel shows what it remembers, and it recalls those memories in future answers.

Verify memory end-to-end:

```bash
python scripts/smoke_test.py
```

## Run with Docker

```bash
docker compose up --build
```

---

## ☁️ Deploy on Alibaba Cloud

Any of these works; the backend is a single stateless container plus a SQLite volume.

**Option A — ECS (simplest):**
1. Create an ECS instance (Ubuntu), open port 8000 in the security group.
2. Install Docker, copy this repo up, create `.env` with your `DASHSCOPE_API_KEY`.
3. `docker compose up -d --build`.

**Option B — Function Compute / Serverless App Engine (SAE):**
1. Build and push the image to **Alibaba Cloud Container Registry (ACR)**.
2. Create a container application from the image; set `DASHSCOPE_API_KEY` (and `TUTOR_DB=/mnt/data/tutor.db`) as environment variables; attach an NAS volume for persistence.
3. Expose port 8000.

> Get your API key from **Alibaba Cloud Model Studio** → API-KEY: <https://bailian.console.aliyun.com/>

---

## Project layout

```
app/
  qwen_client.py   # ☁️ Alibaba Cloud (DashScope) integration — proof file
  memory.py        # 🧠 persistent memory: store, retrieve, decay, forget
  tutor.py         #    tutoring loop: recall → teach → remember → forget
  main.py          #    FastAPI routes + serves the UI
  db.py            #    SQLite schema
static/index.html  #    chat UI with live "what I remember" panel
docs/architecture.html  # editable architecture diagram (export to PNG/PDF)
scripts/smoke_test.py   # proves memory persists across turns
```

## License

[MIT](LICENSE) © 2026 AI Understanding
