"""
CLI tool for testing image search functionality
"""
import os
import sys
import json

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.embedding import EmbeddingGenerator
from src.search import ImageSearchEngine
from src.explainer import ExplanationGenerator


def test_search(query, top_k=5, show_explanations=True):
    """
    Test search functionality with a text query
    
    Args:
        query: Search query string
        top_k: Number of results to return
        show_explanations: Whether to generate explanations
    """
    print(f"\n{'='*60}")
    print(f"Searching for: '{query}'")
    print(f"{'='*60}\n")
    
    # Load image paths
    paths_file = "data/embeddings/image_paths.json"
    if not os.path.exists(paths_file):
        print("Error: Image paths file not found!")
        print("Please run generate_embeddings.py first")
        return
    
    with open(paths_file, 'r') as f:
        image_paths = json.load(f)
    
    # Initialize components
    print("Loading models...")
    embedder = EmbeddingGenerator()
    search_engine = ImageSearchEngine(
        "data/embeddings/image_embeddings.npy",
        image_paths
    )
    
    # Generate query embedding
    print("Processing query...")
    query_embedding = embedder.generate_text_embedding(query)
    
    # Search
    print("Searching...")
    results = search_engine.search(query_embedding, top_k=top_k)
    
    # Display results
    print(f"\nTop {len(results)} Results:")
    print("-" * 60)
    
    for i, (img_path, score) in enumerate(results, 1):
        print(f"\n{i}. {os.path.basename(img_path)}")
        print(f"   Score: {score:.4f}")
        print(f"   Path: {img_path}")
    
    # Generate explanations if requested
    if show_explanations:
        print("\n" + "="*60)
        print("Generating Explanations...")
        print("="*60)
        
        explainer = ExplanationGenerator()
        
        for i, (img_path, score) in enumerate(results, 1):
            explanation = explainer.explain_match(img_path, query, score)
            print(f"\n{i}. {os.path.basename(img_path)}")
            print(f"   {explanation['explanation']}")
    
    print("\n" + "="*60)
    print("Search complete!")
    print("="*60 + "\n")


if __name__ == "__main__":
    # Example queries to test
    test_queries = [
        "sunset over the ocean",
        "people playing sports",
        "delicious food",
        "mountain landscape",
        "cute animals"
    ]
    
    if len(sys.argv) > 1:
        # Use query from command line
        query = " ".join(sys.argv[1:])
        test_search(query, top_k=5, show_explanations=True)
    else:
        # Run example query
        print("No query provided. Using example query.")
        print("Usage: python test_search.py <your search query>")
        test_search(test_queries[0], top_k=3, show_explanations=True)