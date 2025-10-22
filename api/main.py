"""
FastAPI Application for Image Search System
"""
import os
import sys
import json
from typing import List, Optional
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.embedding import EmbeddingGenerator
from src.search import ImageSearchEngine
from src.explainer import ExplanationGenerator


# Pydantic models
class SearchRequest(BaseModel):
    query: str
    top_k: Optional[int] = 5


class SearchResult(BaseModel):
    image_path: str
    score: float
    image_url: str


class SearchResponse(BaseModel):
    query: str
    results: List[SearchResult]
    total_results: int


class ExplanationRequest(BaseModel):
    image_path: str
    query: str
    score: float


class ExplanationResponse(BaseModel):
    image_path: str
    query: str
    description: str
    explanation: str
    similarity_score: float


# Initialize FastAPI app
app = FastAPI(
    title="Image Search API",
    description="Semantic image search with AI-powered explanations",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for models (loaded on startup)
embedder = None
search_engine = None
explainer = None
image_paths = []


@app.on_event("startup")
async def startup_event():
    """Load models and data on startup"""
    global embedder, search_engine, explainer, image_paths
    
    print("Loading models and embeddings...")
    
    # Load image paths
    paths_file = "data/embeddings/image_paths.json"
    if not os.path.exists(paths_file):
        raise FileNotFoundError("Image paths file not found. Run generate_embeddings.py first.")
    
    with open(paths_file, 'r') as f:
        image_paths = json.load(f)
    
    # Initialize models
    embedder = EmbeddingGenerator()
    search_engine = ImageSearchEngine(
        "data/embeddings/image_embeddings.npy",
        image_paths
    )
    explainer = ExplanationGenerator()
    
    print("✓ Models loaded successfully!")


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Image Search API",
        "endpoints": {
            "search": "/search",
            "explain": "/explain",
            "health": "/health"
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "models_loaded": all([embedder, search_engine, explainer]),
        "total_images": len(image_paths)
    }


@app.post("/search", response_model=SearchResponse)
async def search_images(request: SearchRequest):
    """
    Search for images based on text query
    
    Args:
        request: SearchRequest with query and optional top_k
        
    Returns:
        SearchResponse with top matching images
    """
    try:
        # Generate query embedding
        query_embedding = embedder.generate_text_embedding(request.query)
        
        # Search
        results = search_engine.search(query_embedding, top_k=request.top_k)
        
        # Format results
        search_results = [
            SearchResult(
                image_path=img_path,
                score=score,
                image_url=f"/images/{os.path.basename(img_path)}"
            )
            for img_path, score in results
        ]
        
        return SearchResponse(
            query=request.query,
            results=search_results,
            total_results=len(search_results)
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/explain", response_model=ExplanationResponse)
async def explain_result(request: ExplanationRequest):
    """
    Generate explanation for why an image matches a query
    
    Args:
        request: ExplanationRequest with image_path, query, and score
        
    Returns:
        ExplanationResponse with detailed explanation
    """
    try:
        # Generate explanation
        explanation = explainer.explain_match(
            request.image_path,
            request.query,
            request.score
        )
        
        return ExplanationResponse(**explanation)
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# Mount static files (images and frontend)
if os.path.exists("data/images"):
    app.mount("/images", StaticFiles(directory="data/images"), name="images")

if os.path.exists("frontend"):
    app.mount("/static", StaticFiles(directory="frontend"), name="static")
    
    @app.get("/app")
    async def serve_frontend():
        """Serve the frontend HTML"""
        return FileResponse("frontend/index.html")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)