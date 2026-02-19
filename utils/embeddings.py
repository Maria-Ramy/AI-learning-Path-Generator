import json
import os
from typing import List, Dict
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np


class LearningPathRAG:
    """RAG system for retrieving relevant learning resources"""
    
    def __init__(self, data_path: str = "data/learning_resources.json"):
        self.data_path = data_path
        self.model = SentenceTransformer('all-MiniLM-L6-v2')  # Free HuggingFace model
        self.index = None
        self.documents = []
        self.metadata = []
        
        self._load_and_index_data()
    
    def _load_and_index_data(self):
        """Load learning resources and create FAISS index"""
        try:
            with open(self.data_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # Flatten the data structure
            for field, levels in data.items():
                for level, resources in levels.items():
                    for resource in resources:
                        # Create document text for embedding
                        doc_text = f"{field} {level}: {resource['step']} - {resource['resource']}"
                        self.documents.append(doc_text)
                        self.metadata.append({
                            'field': field,
                            'level': level,
                            'step': resource['step'],
                            'resource': resource['resource'],
                            'duration': resource['duration'],
                            'url': resource.get('url', '')
                        })
            
            # Create embeddings
            embeddings = self.model.encode(self.documents)
            
            # Create FAISS index
            dimension = embeddings.shape[1]
            self.index = faiss.IndexFlatL2(dimension)
            self.index.add(np.array(embeddings).astype('float32'))
            
            print(f"✅ Loaded {len(self.documents)} learning resources into RAG system")
        
        except Exception as e:
            print(f"❌ Error loading data: {e}")
            self.documents = []
            self.metadata = []
    
    def retrieve(self, query: str, level: str = None, k: int = 5) -> List[Dict]:
        """
        Retrieve relevant learning resources based on query
        
        Args:
            query: User's learning goal/field
            level: beginner/intermediate/advanced
            k: Number of results to return
        
        Returns:
            List of relevant resources with metadata
        """
        if not self.documents:
            return []
        
        # Encode query
        query_embedding = self.model.encode([query])
        
        # Search in FAISS
        distances, indices = self.index.search(np.array(query_embedding).astype('float32'), k * 2)
        
        # Filter by level if specified
        results = []
        for idx in indices[0]:
            if idx < len(self.metadata):
                meta = self.metadata[idx]
                if level is None or meta['level'] == level:
                    results.append(meta)
                    if len(results) >= k:
                        break
        
        return results
    
    def get_all_fields(self) -> List[str]:
        """Get all available learning fields"""
        with open(self.data_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return list(data.keys())
    
    def get_resources_by_field_and_level(self, field: str, level: str) -> List[Dict]:
        """Get resources for specific field and level"""
        try:
            with open(self.data_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            return data.get(field, {}).get(level, [])
        except:
            return []


if __name__ == "__main__":
    # Test the RAG system
    rag = LearningPathRAG()
    results = rag.retrieve("machine learning", level="beginner", k=3)
    for r in results:
        print(f"- {r['step']} ({r['duration']})")
