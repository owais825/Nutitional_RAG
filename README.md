# 🥗 Nutritional RAG System

A production-ready Retrieval-Augmented Generation (RAG) system for querying nutrition documents using semantic search and AI-powered question answering.

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Docker](https://img.shields.io/badge/docker-ready-brightgreen.svg)](https://www.docker.com/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.109-009688.svg)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## 📋 Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Prerequisites](#prerequisites)
- [Quick Start](#quick-start)
- [Configuration](#configuration)
- [Usage](#usage)
- [API Documentation](#api-documentation)
- [Docker Deployment](#docker-deployment)
- [Development](#development)
- [Project Structure](#project-structure)
- [Tech Stack](#tech-stack)
- [Troubleshooting](#troubleshooting)

## 🎯 Overview

This system processes PDF documents, creates semantic embeddings, stores them in a vector database, and enables natural language querying with AI-generated answers.

**Key Features:**
- 📄 PDF ingestion with intelligent chunking
- 🔍 Semantic search using sentence transformers
- 🤖 AI-powered answer generation via Groq
- ⚡ Fast vector similarity search with Supabase/pgvector
- 🐳 Fully Dockerized for easy deployment
- 🎨 Clean React-based frontend interface
- 🔒 Environment-based configuration

## 🏗️ Architecture

```
┌─────────────┐      HTTP      ┌─────────────┐
│   Frontend  │ ◄─────────────► │   Backend   │
│  (Nginx)    │                 │  (FastAPI)  │
└─────────────┘                 └──────┬──────┘
                                       │
                        ┌──────────────┼──────────────┐
                        │              │              │
                        ▼              ▼              ▼
                   ┌─────────┐  ┌──────────┐  ┌──────────┐
                   │Supabase │  │   Groq   │  │ Sentence │
                   │(pgvector)│  │   LLM    │  │Transform.│
                   └─────────┘  └──────────┘  └──────────┘
```

**Data Flow:**
1. **Ingestion:** PDF → Chunks → Embeddings → Supabase
2. **Query:** User Question → Embedding → Vector Search → Top Chunks
3. **Generation:** Chunks + Question → LLM → AI Answer

## 📦 Prerequisites

### Local Development
- Python 3.11+
- pip
- Virtual environment (recommended)

### Docker Deployment
- Docker 20.10+
- Docker Compose 2.0+

### External Services
- [Supabase Account](https://supabase.com) - Vector database (free tier available)
- [Groq API Key](https://console.groq.com) - LLM access (free tier available)

## 🚀 Quick Start

### Docker (Recommended)

```bash
# 1. Clone and navigate
git clone 
cd Nutritional_RAG

# 2. Create environment file
cp .env.example .env
# Edit .env with your API keys

# 3. Start services
docker-compose up --build

# 4. Access application
# Frontend: http://localhost:3000
# Backend API: http://localhost:8000
# API Docs: http://localhost:8000/docs
```

### Local Development

```bash
# 1. Clone and navigate
git clone 
cd Nutritional_RAG

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment
cp .env.example .env
# Edit .env with your API keys

# 5. Set up Supabase (see Configuration section)

# 6. Ingest documents
python ingest.py

# 7. Start backend
cd backend
python app.py

# 8. Open frontend
# Open frontend/app.html in browser
```

## ⚙️ Configuration

### Environment Variables

Create `.env` in root directory:

```env
# Supabase Configuration
SUPABASE_URL=https://your-project.supabase.co
SUPABASE_SERVICE_ROLE_KEY=your-service-role-key

# Groq API Configuration
GROQ_API_KEY=gsk_your-api-key
```

### Supabase Database Setup

Execute in Supabase SQL Editor:

```sql
-- Enable vector extension
CREATE EXTENSION IF NOT EXISTS vector;

-- Create chunks table
CREATE TABLE IF NOT EXISTS public.chunks(
  id BIGSERIAL PRIMARY KEY,
  doc_id TEXT NOT NULL,
  chunk_index INT NOT NULL,
  content TEXT NOT NULL,
  metadata JSONB DEFAULT '{}'::jsonb,
  embedding VECTOR(768)  -- 768 for all-mpnet-base-v2
);

-- Create vector similarity index
CREATE INDEX IF NOT EXISTS idx_chunks_embedding
ON public.chunks USING ivfflat (embedding vector_cosine_ops)
WITH (lists = 100);

-- Create similarity search function
CREATE OR REPLACE FUNCTION public.match_documents(
  query_embedding VECTOR(768),
  match_count INT DEFAULT 5,
  filter JSONB DEFAULT '{}'::jsonb
)
RETURNS TABLE (
  id BIGINT,
  doc_id TEXT,
  chunk_index INT,
  content TEXT,
  metadata JSONB,
  similarity FLOAT
)
LANGUAGE plpgsql STABLE
AS $$
BEGIN
  RETURN QUERY
  SELECT
    c.id,
    c.doc_id,
    c.chunk_index,
    c.content,
    c.metadata,
    1 - (c.embedding <=> query_embedding) AS similarity
  FROM public.chunks c
  WHERE (filter = '{}'::jsonb) OR (c.metadata @> filter)
  ORDER BY c.embedding <=> query_embedding
  LIMIT match_count;
END;
$$;
```

## 📖 Usage

### Document Ingestion

```bash
# 1. Place PDF in root directory

# 2. Configure ingestion parameters (ingest.py)
PDF_PATH = "your_document.pdf"
DOC_ID = "unique-doc-id-v1"
SENTS_PER_CHUNK = 20  # Sentences per chunk
SENT_OVERLAP = 2      # Overlap between chunks

# 3. Run ingestion
python ingest.py

# Expected output:
# Reading PDF by pages...
# Built 1158 chunks from your_document.pdf
# Generating embeddings...
# Done! Inserted 1158 chunks
```

### Running the Application

#### With Docker:
```bash
docker-compose up
```

#### Locally:
```bash
# Terminal 1 - Backend
cd backend
python app.py

# Terminal 2 - Frontend
cd frontend
python -m http.server 3000
```

### Querying

**Via Frontend:**
1. Open http://localhost:3000
2. Enter question: "What are the benefits of vitamin C?"
3. View AI-generated answer with source citations

**Via API:**
```bash
curl -X POST http://localhost:8000/api/ask \
  -H "Content-Type: application/json" \
  -d '{"query": "What are the benefits of vitamin C?", "top_k": 5}'
```

## 🔌 API Documentation

### Base URL
```
http://localhost:8000
```

### Endpoints

#### `GET /api/health`
Health check endpoint.

**Response:**
```json
{
  "status": "healthy",
  "embedding_model": "all-mpnet-base-v2",
  "llm_available": true
}
```

#### `POST /api/search`
Semantic search for relevant document chunks.

**Request:**
```json
{
  "query": "vitamin C benefits",
  "top_k": 5
}
```

**Response:**
```json
{
  "results": [
    {
      "id": 123,
      "doc_id": "nutrition-v1",
      "content": "Vitamin C is essential for...",
      "metadata": {"page": 15},
      "similarity": 0.923
    }
  ]
}
```

#### `POST /api/ask`
RAG-powered question answering with source citations.

**Request:**
```json
{
  "query": "What are the benefits of vitamin C?",
  "top_k": 5
}
```

**Response:**
```json
{
  "answer": "Vitamin C provides several benefits: 1) Supports immune function (Page 15)...",
  "sources": [
    {
      "page": 15,
      "content": "Vitamin C is essential for...",
      "similarity": 0.923
    }
  ]
}
```

### Interactive Documentation

FastAPI auto-generates interactive API docs:
- **Swagger UI:** http://localhost:8000/docs
- **ReDoc:** http://localhost:8000/redoc

## 🐳 Docker Deployment

### Build and Run

```bash
# Build all services
docker-compose build

# Start in foreground (see logs)
docker-compose up

# Start in background (detached)
docker-compose up -d

# View logs
docker-compose logs -f
docker-compose logs -f backend
docker-compose logs -f frontend

# Stop services
docker-compose down

# Stop and remove volumes
docker-compose down -v
```

### Individual Services

```bash
# Build specific service
docker-compose build backend

# Run specific service
docker-compose up backend

# Restart service
docker-compose restart backend
```

### Container Management

```bash
# List running containers
docker ps

# View resource usage
docker stats

# Execute command in container
docker exec -it rag-backend bash

# View container logs
docker logs rag-backend
```

### Cleanup

```bash
# Remove stopped containers
docker-compose down

# Remove all (containers, networks, volumes)
docker-compose down -v

# Clean Docker system
docker system prune -a
```

## 🛠️ Development

### Project Structure

```
Nutritional_RAG/
├── backend/
│   ├── app.py              # FastAPI application
│   └── Dockerfile          # Backend container
├── frontend/
│   ├── app.html            # React SPA
│   ├── nginx.conf          # Nginx config (optional)
│   └── Dockerfile          # Frontend container
├── ingest.py               # PDF ingestion pipeline
├── requirements.txt        # Python dependencies
├── docker-compose.yml      # Multi-container orchestration
├── .dockerignore          # Docker build exclusions
├── .env                    # Environment variables
├── .gitignore             # Git exclusions
└── README.md              # This file
```

### Component Details

#### `ingest.py` - Document Ingestion Pipeline

```python
# Pipeline stages:
1. PDF Extraction      → Extract text using PyMuPDF
2. Text Cleaning       → Normalize whitespace, fix hyphenation
3. Sentence Chunking   → Group 20 sentences with 2 overlap
4. Token Limiting      → Enforce max 1300 tokens per chunk
5. Embedding Gen       → Generate 768-dim vectors
6. Batch Upload        → Insert 200 chunks at a time
```

**Key Parameters:**
- `SENTS_PER_CHUNK = 20` - Sentences per chunk
- `SENT_OVERLAP = 2` - Overlap between chunks
- `MAX_TOKENS = 1300` - Maximum tokens per chunk
- `MIN_TOKENS = 50` - Minimum tokens per chunk
- `BATCH_EMBED = 100` - Embedding batch size
- `BATCH_INSERT = 200` - Database insert batch size

#### `backend/app.py` - REST API

```python
# Core functionality:
- FastAPI app with CORS middleware
- Sentence transformer model loading
- Supabase client initialization
- Groq LLM client setup
- /api/search endpoint (semantic search)
- /api/ask endpoint (RAG pipeline)
- /api/health endpoint (health check)
```

**Key Functions:**
- `search_documents()` - Vector similarity search
- `ask_question()` - RAG: search + LLM generation

#### `frontend/app.html` - User Interface

```javascript
// Features:
- React 18 with hooks (useState)
- Tailwind CSS for styling
- Two modes: Ask AI / Search Only
- Real-time API communication
- Source citation display
- Error handling and loading states
```

### Modifying Configuration

#### Change Chunk Size

Edit `ingest.py`:
```python
SENTS_PER_CHUNK = 30  # Increase chunk size
SENT_OVERLAP = 3      # Increase overlap
```

#### Change LLM Model

Edit `backend/app.py`:
```python
# Available Groq models:
model="llama-3.3-70b-versatile"    # Recommended
model="llama-3.1-8b-instant"       # Fastest
model="mixtral-8x7b-32768"         # Alternative
model="gemma2-9b-it"               # Lightweight
```

#### Change Embedding Model

Edit `ingest.py` and `backend/app.py`:
```python
# Current (768 dimensions):
model = SentenceTransformer('all-mpnet-base-v2')

# Alternative (384 dimensions, faster):
model = SentenceTransformer('all-MiniLM-L6-v2')
```

**Important:** Update Supabase vector dimension:
```sql
ALTER TABLE chunks 
ALTER COLUMN embedding TYPE VECTOR(384);
```

#### Add New Document

```python
# 1. Edit ingest.py
PDF_PATH = "new_document.pdf"
DOC_ID = "new-doc-v1"  # Unique identifier

# 2. Run ingestion
python ingest.py

# 3. Verify in Supabase
SELECT COUNT(*) FROM chunks WHERE doc_id = 'new-doc-v1';
```

### Running Tests

```bash
# Health check
curl http://localhost:8000/api/health

# Search test
curl -X POST http://localhost:8000/api/search \
  -H "Content-Type: application/json" \
  -d '{"query": "protein", "top_k": 3}'

# RAG test
curl -X POST http://localhost:8000/api/ask \
  -H "Content-Type: application/json" \
  -d '{"query": "What is protein?", "top_k": 5}'

# Load test (optional)
pip install locust
locust -f tests/load_test.py
```

### Code Style

```bash
# Format code
black backend/app.py ingest.py

# Lint
flake8 backend/app.py ingest.py

# Type check
mypy backend/app.py
```

## 🧰 Tech Stack

### Backend
| Technology | Purpose | Version |
|-----------|---------|---------|
| FastAPI | Web framework | 0.109+ |
| Uvicorn | ASGI server | 0.27+ |
| Sentence Transformers | Embeddings | 3.3+ |
| Supabase | Database client | 2.9+ |
| Groq | LLM API | 0.11+ |
| Pydantic | Validation | 2.5+ |

### Frontend
| Technology | Purpose | Version |
|-----------|---------|---------|
| React | UI framework | 18 |
| Tailwind CSS | Styling | 3.x |
| Nginx | Static server | Alpine |

### Machine Learning
| Model | Task | Dimensions |
|-------|------|-----------|
| all-mpnet-base-v2 | Embeddings | 768 |
| Llama 3.3 70B | Text generation | - |

### Infrastructure
| Technology | Purpose |
|-----------|---------|
| Docker | Containerization |
| Docker Compose | Orchestration |
| PostgreSQL | Database |
| pgvector | Vector extension |

## 🐛 Troubleshooting

### Common Issues

#### Module Not Found
```bash
# Error: No module named 'sentence_transformers'
pip install sentence-transformers

# Error: No module named 'fastapi'
pip install -r requirements.txt
```

#### Backend 500 Error
```bash
# Check logs
docker-compose logs backend

# Common causes:
# 1. Missing .env variables
# 2. Wrong Supabase credentials
# 3. Groq API rate limit
# 4. Model loading failure
```

#### CORS Errors
Verify CORS configuration in `backend/app.py`:
```python
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production: specify exact origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
```

#### Slow Ingestion
```python
# Increase batch sizes in ingest.py:
BATCH_EMBED = 200   # From 100
BATCH_INSERT = 500  # From 200

# Use GPU (if available):
pip install sentence-transformers[gpu]
```

#### Docker Build Fails
```bash
# Clear cache and rebuild
docker-compose down -v
docker system prune -a
docker-compose build --no-cache

# Check Dockerfile syntax
docker build -f backend/Dockerfile .
```

### Debug Mode

Enable verbose logging:

```python
# In backend/app.py
import logging
logging.basicConfig(level=logging.DEBUG)
```

```bash
# Docker logs
docker-compose logs -f --tail=100 backend
```

### Performance Optimization

#### Database Indexing
```sql
-- Increase index lists
DROP INDEX idx_chunks_embedding;
CREATE INDEX idx_chunks_embedding
ON chunks USING ivfflat (embedding vector_cosine_ops)
WITH (lists = 200);  -- Increase from 100

ANALYZE chunks;
```

#### Model Caching
```dockerfile
# Pre-download model in Dockerfile
RUN python -c "from sentence_transformers import SentenceTransformer; \
    SentenceTransformer('all-mpnet-base-v2')"
```

#### Batch Processing
```python
# Increase batch sizes
BATCH_EMBED = 200
BATCH_INSERT = 500
```

### Getting Help

- **Check logs:** `docker-compose logs -f`
- **Verify setup:** Run health check endpoints
- **Test components:** Test each service individually
- **Review docs:** Check Supabase/Groq documentation

## 📄 License

This project is licensed under the MIT License.

## 🙏 Acknowledgments

- Supabase for vector database infrastructure
- Groq for fast LLM inference
- Sentence Transformers for embedding models
- FastAPI for modern Python web framework

---

**Built for the AI community 🤖**

**Questions?** Open an issue on GitHub




