"""
evaluate.py — RAGAS Evaluation for Nutritional RAG (Rate-limit safe version)
=============================================================================
Run this script to evaluate your RAG pipeline quality.

Install deps first:
    pip install ragas datasets langchain-groq langchain-huggingface

Usage:
    python evaluate.py
"""
import os
import json
import time
import logging
from dotenv import load_dotenv
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_recall,
    context_precision,
)
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
import requests

load_dotenv()
logging.basicConfig(level=logging.WARNING)   # Suppress httpx noise
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# ─────────────────────────────────────────────
# GROUND TRUTH TEST DATASET
# ─────────────────────────────────────────────

TEST_DATASET = [
    {
        "question": "What are the main functions of vitamin C in the body?",
        "ground_truth": (
            "Vitamin C is an essential antioxidant that supports immune function, "
            "collagen synthesis, wound healing, and iron absorption."
        ),
    },
    {
        "question": "How much protein does an adult need per day?",
        "ground_truth": (
            "The recommended dietary allowance for protein is 0.8 grams per kilogram "
            "of body weight per day for adults."
        ),
    },
    {
        "question": "What foods are high in calcium?",
        "ground_truth": (
            "Foods high in calcium include dairy products like milk, cheese and yogurt, "
            "as well as leafy greens, tofu, almonds, and fortified foods."
        ),
    },
    {
        "question": "What are the effects of iron deficiency?",
        "ground_truth": (
            "Iron deficiency can lead to anemia, causing fatigue, weakness, pale skin, "
            "shortness of breath, and impaired immune function."
        ),
    },
    {
        "question": "What is the role of dietary fiber in digestion?",
        "ground_truth": (
            "Dietary fiber aids digestion by adding bulk to stool, promoting regular "
            "bowel movements, feeding beneficial gut bacteria, and reducing the risk "
            "of constipation and colorectal disease."
        ),
    },
    {
        "question": "What are omega-3 fatty acids and why are they important?",
        "ground_truth": (
            "Omega-3 fatty acids are essential fats found in fish and flaxseeds. "
            "They support heart health, brain function, and reduce inflammation."
        ),
    },
    {
        "question": "What happens if you consume too much sodium?",
        "ground_truth": (
            "Excessive sodium intake can raise blood pressure, increase risk of "
            "cardiovascular disease, cause water retention, and strain the kidneys."
        ),
    },
    {
        "question": "What is the sugar index and how does it affect blood glucose?",
        "ground_truth": (
            "The glycemic index measures how quickly a carbohydrate-containing food "
            "raises blood glucose levels compared to pure glucose."
        ),
    },
]


# ─────────────────────────────────────────────
# HELPER: Call your RAG backend
# ─────────────────────────────────────────────

def query_rag(question: str, top_k: int = 5) -> dict:
    """Call the /api/ask endpoint and return answer + contexts."""
    try:
        response = requests.post(
            f"{BACKEND_URL}/api/ask",
            json={"query": question, "top_k": top_k},
            timeout=30,
        )
        response.raise_for_status()
        data = response.json()
        return {
            "answer": data.get("answer", ""),
            "contexts": [s["content"] for s in data.get("sources", [])],
        }
    except Exception as e:
        logger.error(f"Failed to query RAG for: {question[:60]} — {e}")
        return {"answer": "No answer available.", "contexts": ["No context available."]}


# ─────────────────────────────────────────────
# BUILD RAGAS DATASET
# ─────────────────────────────────────────────

def build_eval_dataset() -> Dataset:
    logger.info(f"Querying RAG backend for {len(TEST_DATASET)} questions...")

    questions, answers, contexts, ground_truths = [], [], [], []

    for i, item in enumerate(TEST_DATASET):
        logger.info(f"  [{i+1}/{len(TEST_DATASET)}] {item['question'][:60]}...")
        result = query_rag(item["question"])

        questions.append(item["question"])
        answers.append(result["answer"] or "No answer available.")
        contexts.append(result["contexts"] if result["contexts"] else ["No context available."])
        ground_truths.append(item["ground_truth"])

        time.sleep(1)  # Small delay between backend calls

    return Dataset.from_dict(
        {
            "question": questions,
            "answer": answers,
            "contexts": contexts,
            "ground_truth": ground_truths,
        }
    )


# ─────────────────────────────────────────────
# RUN EVALUATION — Sequential to avoid 429s
# ─────────────────────────────────────────────

def run_evaluation():
    # Use 8B model — much higher rate limits than 70B on Groq free tier
    llm = ChatGroq(
        model="llama-3.1-8b-instant",
        api_key=GROQ_API_KEY,
        temperature=0,
        max_retries=5,
    )

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-mpnet-base-v2"
    )

    logger.info("Building evaluation dataset...")
    dataset = build_eval_dataset()

    logger.info("Running RAGAS evaluation (this takes a few minutes)...\n")

    results = evaluate(
        dataset=dataset,
        metrics=[
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall,
        ],
        llm=llm,
        embeddings=embeddings,
        raise_exceptions=False,
    )

    return results, dataset


# ─────────────────────────────────────────────
# DISPLAY + SAVE RESULTS
# ─────────────────────────────────────────────

def display_results(results, dataset):
    scores = results.to_pandas()

    print("\n" + "=" * 62)
    print("📊  RAGAS EVALUATION RESULTS — Nutritional RAG")
    print("=" * 62)

    metrics = {
        "faithfulness":      "Faithfulness       (no hallucination)  ",
        "answer_relevancy":  "Answer Relevancy   (on-topic answers)  ",
        "context_precision": "Context Precision  (retrieval quality) ",
        "context_recall":    "Context Recall     (retrieval coverage)",
    }

    summary = {}
    for key, label in metrics.items():
        if key in scores.columns:
            col = scores[key].dropna()
            mean_val = float(col.mean()) if len(col) > 0 else 0.0
            summary[key] = round(mean_val, 4)
            bar = "█" * int(mean_val * 20) + "░" * (20 - int(mean_val * 20))
            status = "✅" if mean_val >= 0.7 else "⚠️ " if mean_val >= 0.5 else "❌"
            print(f"  {status} {label}: {mean_val:.4f}  [{bar}]")

    print("=" * 62)

    overall = sum(summary.values()) / max(len(summary), 1)
    print(f"\n Overall Score: {overall:.4f} / 1.0000")

    if overall >= 0.8:
        print("  Excellent RAG pipeline!")
    elif overall >= 0.6:
        print(" Good, but room for improvement.")
    else:
        print(" Needs significant improvement.")

    print("\n" + "─" * 62)
    print("Improvement Tips:")
    if summary.get("faithfulness", 1) < 0.7:
        print("  • Low Faithfulness → Lower temperature in Groq call")
    if summary.get("answer_relevancy", 1) < 0.7:
        print("  • Low Relevancy    → Tighten the system prompt")
    if summary.get("context_precision", 1) < 0.7:
        print("  • Low Precision    → Reduce top_k from 5 to 3")
    if summary.get("context_recall", 1) < 0.7:
        print("  • Low Recall       → Reduce SENTS_PER_CHUNK in ingest.py")

    print("\n" + "─" * 62)
    print("Per-Question Breakdown:")
    print("─" * 62)
    questions = dataset["question"]
    for i, row in scores.iterrows():
        q = questions[i][:55] if i < len(questions) else f"Q{i+1}"
        faith = row.get("faithfulness", float("nan"))
        relev = row.get("answer_relevancy", float("nan"))
        prec  = row.get("context_precision", float("nan"))
        rec   = row.get("context_recall", float("nan"))

        def fmt(v):
            return f"{v:.3f}" if v == v else " N/A "

        print(f"  Q{i+1}: {q}...")
        print(f"       Faith: {fmt(faith)} | Relevancy: {fmt(relev)} | Precision: {fmt(prec)} | Recall: {fmt(rec)}")

    output_path = "evaluation_results.json"
    with open(output_path, "w") as f:
        json.dump(
            {
                "summary": summary,
                "overall": round(overall, 4),
                "per_question": scores.fillna(0).to_dict(orient="records"),
            },
            f,
            indent=2,
        )
    print(f"\n  Full results saved to: {output_path}")
    print("=" * 62 + "\n")


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    if not GROQ_API_KEY:
        raise ValueError("GROQ_API_KEY not found in environment variables.")

    results, dataset = run_evaluation()
    display_results(results, dataset)