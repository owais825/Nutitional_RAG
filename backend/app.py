from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from supabase import create_client, Client
from groq import Groq
import os
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(title="Nutrition RAG API")

# CORS - allow frontend to connect
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify your frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize clients
SUPABASE_URL = os.environ["SUPABASE_URL"]
SUPABASE_SERVICE_ROLE_KEY = os.environ["SUPABASE_SERVICE_ROLE_KEY"]
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")

print("Loading embedding model...")
embed_model = SentenceTransformer('all-mpnet-base-v2')
sb: Client = create_client(SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY)
groq_client = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None

# Request/Response models
class QueryRequest(BaseModel):
    query: str
    top_k: int = 5

class SearchResponse(BaseModel):
    results: list
    
class RAGResponse(BaseModel):
    answer: str
    sources: list

# Routes
@app.get("/")
def read_root():
    return {
        "message": "Nutrition RAG API",
        "endpoints": {
            "search": "/api/search",
            "ask": "/api/ask"
        }
    }

@app.post("/api/search", response_model=SearchResponse)
def search_documents(request: QueryRequest):
    """Search for relevant document chunks"""
    try:
        # Generate embedding
        query_embedding = embed_model.encode(request.query).tolist()
        
        # Search in Supabase
        response = sb.rpc(
            'match_documents',
            {
                'query_embedding': query_embedding,
                'match_count': request.top_k,
                'filter': {}
            }
        ).execute()
        
        return {"results": response.data}
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/ask", response_model=RAGResponse)
def ask_question(request: QueryRequest):
    """RAG: Search + Generate Answer"""
    try:
        print(f"Received query: {request.query}")
        
        # 1. Search for relevant chunks
        print("Generating embedding...")
        query_embedding = embed_model.encode(request.query).tolist()
        
        print("Searching Supabase...")
        response = sb.rpc(
            'match_documents',
            {
                'query_embedding': query_embedding,
                'match_count': request.top_k,
                'filter': {}
            }
        ).execute()
        
        chunks = response.data
        print(f"Found {len(chunks)} chunks")
        
        if not chunks:
            return {
                "answer": "I couldn't find any relevant information in the document.",
                "sources": []
            }
        
        # 2. Build context
        context = "\n\n".join([
            f"[Page {chunk['metadata'].get('page', 'N/A')}]: {chunk['content']}"
            for chunk in chunks
        ])
        
        # 3. Generate answer with LLM
        if groq_client:
            print("Generating answer with Groq...")
            prompt = f"""You are a helpful nutrition assistant. Answer the user's question based ONLY on the provided context from a nutrition document.

Context:
{context}

Question: {request.query}

Instructions:
- Answer based ONLY on the context provided
- If the answer is not in the context, say "I don't have enough information to answer that."
- Cite the page number when referencing information (e.g., "According to page 5...")
- Be concise, accurate, and helpful

Answer:"""
            
            completion = groq_client.chat.completions.create(
                model="llama-3.3-70b-versatile",  # ✅ UPDATED MODEL
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=500
            )
            
            answer = completion.choices[0].message.content
            print("Answer generated successfully")
        else:
            print("Warning: No Groq client, using fallback")
            answer = f"Found {len(chunks)} relevant sections. Please configure GROQ_API_KEY for AI-generated answers."
        
        # 4. Format sources
        sources = [
            {
                "page": chunk['metadata'].get('page', 'N/A'),
                "content": chunk['content'][:200] + "...",
                "similarity": chunk['similarity']
            }
            for chunk in chunks
        ]
        
        return {
            "answer": answer,
            "sources": sources
        }
    
    except Exception as e:
        print(f"ERROR in ask_question: {str(e)}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/health")
def health_check():
    return {
        "status": "healthy",
        "embedding_model": "all-mpnet-base-v2",
        "llm_available": groq_client is not None
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)