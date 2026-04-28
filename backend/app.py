"""
backend/app.py — FastAPI + Guardrails + Built-in Metrics
=========================================================
Tracks per-request:
  - Total latency, embedding latency, LLM latency
  - Token usage (input/output)
  - Cost per request (Groq pricing)
  - Top similarity score
  - Guardrail events

GET /api/metrics  — returns all tracked stats live
"""


import os
import time
import logging
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from supabase import create_client, Client
from groq import Groq
from dotenv import load_dotenv
from guardrails import check_input, check_output

load_dotenv()
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("rag.log"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)

app = FastAPI(title="Nutritional RAG API", version="1.2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Config ─────────────────────────────────────────────────────────────────────
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_SERVICE_ROLE_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL   = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

GROQ_PRICE = {
    "llama-3.3-70b-versatile": {"input": 0.59, "output": 0.79},
    "llama-3.1-8b-instant":    {"input": 0.05, "output": 0.08},
}

embedding_model = SentenceTransformer("all-mpnet-base-v2")
supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)
groq_client = Groq(api_key=GROQ_API_KEY)

logger.info("Models and clients loaded.")

# ── In-memory metrics store ────────────────────────────────────────────────────
_request_log: list[dict] = []


def _record(entry: dict):
    _request_log.append(entry)
    logger.info(
        f"[METRICS] latency={entry['total_latency_s']:.3f}s | "
        f"embed={entry['embed_latency_s']:.3f}s | "
        f"llm={entry['llm_latency_s']:.3f}s | "
        f"tokens_in={entry['tokens_in']} | "
        f"tokens_out={entry['tokens_out']} | "
        f"cost=${entry['cost_usd']:.6f} | "
        f"similarity={entry['top_similarity']:.3f} | "
        f"guardrail={entry['guardrail_event']}"
    )


# ── Schemas ────────────────────────────────────────────────────────────────────
class QueryRequest(BaseModel):
    query: str
    top_k: int = 5


class SearchResult(BaseModel):
    id: int
    doc_id: str
    content: str
    metadata: dict
    similarity: float


class SearchResponse(BaseModel):
    results: list[SearchResult]


class AskResponse(BaseModel):
    answer: str
    sources: list
    guardrail_warning: str = ""
    latency_s: float = 0.0
    cost_usd: float = 0.0


# ── Core functions ─────────────────────────────────────────────────────────────
def search_documents(query: str, top_k: int = 5) -> list:
    query_embedding = embedding_model.encode(query).tolist()
    response = supabase.rpc(
        "match_documents",
        {"query_embedding": query_embedding, "match_count": top_k},
    ).execute()
    return response.data or []


def generate_answer(question: str, contexts: list[str]) -> tuple[str, dict]:
    """Returns (answer_text, usage_dict)"""
    context_text = "\n\n".join(
        [f"[Source {i+1}]: {ctx}" for i, ctx in enumerate(contexts)]
    )
    prompt = f"""You are a nutrition expert assistant. Answer the question based ONLY
on the provided context. If the context doesn't contain enough information,
say so clearly. Do not make up information.

Context:
{context_text}

Question: {question}

Answer:"""

    response = groq_client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
        max_tokens=1024,
    )
    usage = {
        "tokens_in":  response.usage.prompt_tokens,
        "tokens_out": response.usage.completion_tokens,
    }
    return response.choices[0].message.content.strip(), usage


def _calc_cost(tokens_in: int, tokens_out: int) -> float:
    pricing = GROQ_PRICE.get(GROQ_MODEL, {"input": 0.59, "output": 0.79})
    return (tokens_in / 1_000_000) * pricing["input"] + \
           (tokens_out / 1_000_000) * pricing["output"]


# ── Endpoints ──────────────────────────────────────────────────────────────────

@app.get("/api/health")
def health_check():
    return {
        "status": "healthy",
        "embedding_model": "all-mpnet-base-v2",
        "llm_model": GROQ_MODEL,
        "llm_available": bool(GROQ_API_KEY),
        "guardrails": "enabled",
        "total_requests": len(_request_log),
    }


@app.get("/api/metrics")
def get_metrics():
    """
    Live stats since server started:
    - Latency: p50, p90, p95, p99, avg, min, max
    - LLM latency: p50, p95, avg
    - Token usage: total and avg per request
    - Cost: total and avg per request
    - Guardrail: block count and block rate
    - Similarity: avg top score
    """
    if not _request_log:
        return {"message": "No requests recorded yet."}

    latencies = sorted(r["total_latency_s"] for r in _request_log)
    llm_lats  = sorted(r["llm_latency_s"]   for r in _request_log)
    n = len(latencies)

    def percentile(data, p):
        idx = max(0, int(len(data) * p / 100) - 1)
        return round(data[idx], 3)

    total_tokens_in  = sum(r["tokens_in"]  for r in _request_log)
    total_tokens_out = sum(r["tokens_out"] for r in _request_log)
    total_cost       = sum(r["cost_usd"]   for r in _request_log)
    blocked_count    = sum(1 for r in _request_log if r["guardrail_event"] != "none")

    return {
        "total_requests": n,
        "latency": {
            "p50_s": percentile(latencies, 50),
            "p90_s": percentile(latencies, 90),
            "p95_s": percentile(latencies, 95),
            "p99_s": percentile(latencies, 99),
            "avg_s": round(sum(latencies) / n, 3),
            "min_s": round(latencies[0], 3),
            "max_s": round(latencies[-1], 3),
        },
        "llm_latency": {
            "p50_s": percentile(llm_lats, 50),
            "p95_s": percentile(llm_lats, 95),
            "avg_s": round(sum(llm_lats) / n, 3),
        },
        "tokens": {
            "total_input":  total_tokens_in,
            "total_output": total_tokens_out,
            "avg_input":    round(total_tokens_in / n, 1),
            "avg_output":   round(total_tokens_out / n, 1),
        },
        "cost": {
            "total_usd":       round(total_cost, 6),
            "avg_per_request": round(total_cost / n, 6),
            "model":           GROQ_MODEL,
        },
        "guardrails": {
            "blocked_requests": blocked_count,
            "block_rate_pct":   round(blocked_count / n * 100, 1),
        },
        "similarity": {
            "avg_top": round(
                sum(r["top_similarity"] for r in _request_log) / n, 3
            ),
        },
    }


@app.post("/api/search", response_model=SearchResponse)
def search(request: QueryRequest):
    allowed, reason = check_input(request.query)
    if not allowed:
        raise HTTPException(status_code=400, detail=reason)
    results = search_documents(request.query, request.top_k)
    return SearchResponse(results=results)


@app.post("/api/ask", response_model=AskResponse)
def ask_question(request: QueryRequest):
    t_start = time.perf_counter()

    # ── 1. INPUT GUARDRAIL ────────────────────────────────────────────────────
    allowed, reason = check_input(request.query)
    if not allowed:
        logger.info(f"Input blocked: {reason}")
        _record({
            "total_latency_s": round(time.perf_counter() - t_start, 3),
            "embed_latency_s": 0, "llm_latency_s": 0,
            "tokens_in": 0, "tokens_out": 0, "cost_usd": 0,
            "top_similarity": 0, "guardrail_event": "input_blocked",
        })
        raise HTTPException(status_code=400, detail=reason)

    # ── 2. RETRIEVAL ──────────────────────────────────────────────────────────
    t_embed = time.perf_counter()
    results = search_documents(request.query, request.top_k)
    embed_latency = time.perf_counter() - t_embed

    if not results:
        _record({
            "total_latency_s": round(time.perf_counter() - t_start, 3),
            "embed_latency_s": round(embed_latency, 3),
            "llm_latency_s": 0, "tokens_in": 0, "tokens_out": 0,
            "cost_usd": 0, "top_similarity": 0, "guardrail_event": "no_results",
        })
        return AskResponse(
            answer="I couldn't find any relevant information for your question.",
            sources=[], guardrail_warning="no_results",
        )

    top_similarity = results[0].get("similarity", 0.0)
    contexts = [r["content"] for r in results]
    sources = [
        {
            "page":       r.get("metadata", {}).get("page", "N/A"),
            "content":    r["content"][:300],
            "similarity": round(r.get("similarity", 0.0), 4),
        }
        for r in results
    ]

    # ── 3. GENERATION ─────────────────────────────────────────────────────────
    t_llm = time.perf_counter()
    raw_answer, usage = generate_answer(request.query, contexts)
    llm_latency = time.perf_counter() - t_llm

    cost = _calc_cost(usage["tokens_in"], usage["tokens_out"])

    # ── 4. OUTPUT GUARDRAIL ───────────────────────────────────────────────────
    final_answer, final_sources, warning = check_output(
        answer=raw_answer,
        sources=sources,
        top_similarity=top_similarity,
    )

    total_latency = time.perf_counter() - t_start

    # ── 5. RECORD METRICS ─────────────────────────────────────────────────────
    _record({
        "total_latency_s": round(total_latency, 3),
        "embed_latency_s": round(embed_latency, 3),
        "llm_latency_s":   round(llm_latency, 3),
        "tokens_in":       usage["tokens_in"],
        "tokens_out":      usage["tokens_out"],
        "cost_usd":        round(cost, 6),
        "top_similarity":  round(top_similarity, 3),
        "guardrail_event": warning if warning else "none",
    })

    return AskResponse(
        answer=final_answer,
        sources=final_sources,
        guardrail_warning=warning,
        latency_s=round(total_latency, 3),
        cost_usd=round(cost, 6),
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)