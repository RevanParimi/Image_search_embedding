# Image Search System

A semantic image search system with AI-powered explanations using CLIP and BLIP models.

## Features

- 🔍 *Semantic Search*: Natural language queries to find relevant images
- 🤖 *AI Explanations*: Automated explanations for why images match queries
- ⚡ *Fast Search*: Sub-3 second response times
- 🚀 *REST API*: Easy-to-use FastAPI endpoints
- 🐳 *Docker Ready*: Containerized for easy deployment

## Prerequisites

- Python 3.10+
- CUDA-capable GPU (recommended) or CPU
- 8GB+ RAM
- 2GB+ disk space for models

## Quick Start

### 1. Clone and Setup

bash
# Clone repository
git clone <your-repo-url>
cd image-search-system

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt


### 2. Download Images

bash
# Download images from CSV
python scripts/download_images.py

# This will download images to data/images/
# Note: Full dataset is ~1.5GB with 25,000 images
# You can modify the script to download fewer images for testing


### 3. Generate Embeddings

bash
# Generate embeddings for all images (one-time process)
python scripts/generate_embeddings.py

# This creates:
# - data/embeddings/image_embeddings.npy
# - data/embeddings/image_paths.json
# - data/embeddings/metadata.json


### 4. Test Search (CLI)

bash
# Test search functionality
python scripts/test_search.py "sunset over the ocean"
python scripts/test_search.py "people playing sports"


### 5. Run API Server

bash
# Start FastAPI server
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

# API will be available at:
# - http://localhost:8000
# - API docs: http://localhost:8000/docs
# - Frontend: http://localhost:8000/app


## API Usage

### Search Endpoint

bash
curl -X POST "http://localhost:8000/search" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "beautiful sunset",
    "top_k": 5
  }'


Response:
json
{
  "query": "beautiful sunset",
  "results": [
    {
      "image_path": "data/images/0001.jpg",
      "score": 0.342,
      "image_url": "/images/0001.jpg"
    }
  ],
  "total_results": 5
}


### Explanation Endpoint

bash
curl -X POST "http://localhost:8000/explain" \
  -H "Content-Type: application/json" \
  -d '{
    "image_path": "data/images/0001.jpg",
    "query": "beautiful sunset",
    "score": 0.342
  }'


Response:
json
{
  "image_path": "data/images/0001.jpg",
  "query": "beautiful sunset",
  "description": "a sunset over the ocean with orange sky",
  "explanation": "This image matches your query...",
  "similarity_score": 0.342
}


## Docker Deployment

### Build and Run

bash
# Build image
docker build -t image-search-system .

# Run container
docker run -p 8000:8000 \
  -v $(pwd)/data:/app/data \
  image-search-system


### Using Docker Compose

bash
# Start services
docker-compose up -d

# View logs
docker-compose logs -f

# Stop services
docker-compose down


## Project Structure


image-search-system/
├── data/
│   ├── photos_url.csv           # Image URLs dataset
│   ├── images/                  # Downloaded images
│   └── embeddings/              # Generated embeddings
├── scripts/
│   ├── download_images.py       # Download script
│   ├── generate_embeddings.py   # Embedding generation
│   └── test_search.py           # CLI testing tool
├── src/
│   ├── embedding.py             # CLIP embeddings
│   ├── search.py                # Search engine
│   └── explainer.py             # BLIP explanations
├── api/
│   └── main.py                  # FastAPI application
├── frontend/
│   ├── index.html               # Web interface
│   ├── style.css
│   └── script.js
├── requirements.txt
├── Dockerfile
└── docker-compose.yml


## Technology Stack

- *Embeddings*: OpenAI CLIP (ViT-B/32)
- *Explanations*: Salesforce BLIP
- *API*: FastAPI + Uvicorn
- *Search*: NumPy cosine similarity
- *Frontend*: Vanilla HTML/CSS/JS

## Performance

- *Search Latency*: < 3 seconds for top 5 results
- *Embedding Generation*: ~2-5 seconds per image
- *Memory Usage*: ~2-4GB (models loaded in memory)

## Configuration

Edit .env file to customize:

bash
CLIP_MODEL=ViT-B/32
BLIP_MODEL=Salesforce/blip-image-captioning-base
API_PORT=8000
DEFAULT_TOP_K=5


## Troubleshooting

### Models not loading
bash
# Clear cache and reinstall
pip cache purge
pip install --no-cache-dir -r requirements.txt


### CUDA out of memory
bash
# Use CPU instead
export CUDA_VISIBLE_DEVICES=""


### Slow search performance
- Ensure embeddings are pre-generated
- Use GPU for faster embedding generation
- Reduce top_k parameter

## License

MIT License

## Acknowledgments

- OpenAI CLIP: https://github.com/openai/CLIP
- Salesforce BLIP: https://huggingface.co/Salesforce/blip-image-captioning-base