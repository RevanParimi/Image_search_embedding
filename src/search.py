"""
Semantic Search Engine for Image Retrieval
"""
import numpy as np
from typing import List, Tuple


class ImageSearchEngine:
    def __init__(self, embeddings_path=None, image_paths=None):
        """
        Initialize search engine with precomputed embeddings
        
        Args:
            embeddings_path: Path to .npy file containing image embeddings
            image_paths: List of image file paths corresponding to embeddings
        """
        print(f"Loading embeddings from {embeddings_path}...")
        self.embeddings = np.load(embeddings_path)
        self.image_paths = image_paths
        print(f"Loaded {len(self.embeddings)} image embeddings")
        
    def cosine_similarity(self, query_embedding, image_embeddings):
        """
        Calculate cosine similarity between query and all images
        
        Args:
            query_embedding: Query embedding vector (512,)
            image_embeddings: Matrix of image embeddings (N, 512)
            
        Returns:
            Array of similarity scores (N,)
        """
        # Embeddings are already normalized, so dot product = cosine similarity
        similarities = np.dot(image_embeddings, query_embedding)
        return similarities
    
    def search(self, query_embedding, top_k=5) -> List[Tuple[str, float]]:
        """
        Search for most similar images to query
        
        Args:
            query_embedding: Embedding vector for search query
            top_k: Number of results to return (default: 5)
            
        Returns:
            List of tuples (image_path, similarity_score) sorted by relevance
        """
        # Calculate similarities
        similarities = self.cosine_similarity(query_embedding, self.embeddings)
        
        # Get top K indices
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        
        # Build results
        results = [
            (self.image_paths[idx], float(similarities[idx]))
            for idx in top_indices
        ]
        
        return results
    
    def batch_search(self, query_embeddings, top_k=5):
        """
        Search for multiple queries at once
        
        Args:
            query_embeddings: Array of query embeddings (M, 512)
            top_k: Number of results per query
            
        Returns:
            List of result lists, one per query
        """
        all_results = []
        
        for query_emb in query_embeddings:
            results = self.search(query_emb, top_k)
            all_results.append(results)
            
        return all_results