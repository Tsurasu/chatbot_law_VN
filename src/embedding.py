"""
embedding model wrapper
"""

import os
from typing import List, Union, Optional
import torch
import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
from build.config import RAGConfig


class VNLawEmbedder:
    """wrapper for embedding model"""
    
    def __init__(
        self, 
        model_name: Optional[str] = None,
        model_cache_dir: Optional[str] = None,
        device: Optional[str] = None
    ):
        """init embedding model"""
        self.model_name = model_name or RAGConfig.EMBEDDING_MODEL_NAME
        self.model_cache_dir = model_cache_dir or RAGConfig.EMBEDDING_MODEL_CACHE_DIR
        os.makedirs(self.model_cache_dir, exist_ok=True)
        
        # Determine device
        if device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
        
        print(f"Loading embedding model: {self.model_name}")
        print(f"Using device: {self.device}")
        
        # Check if model_name is a local path
        if os.path.isdir(self.model_name) or (os.path.isabs(self.model_name) and os.path.exists(self.model_name)):
            # Load from local path
            model_path = self.model_name
            print(f"Loading from local path: {model_path}")
        else:
            # Check if model exists in cache
            cache_model_name = self.model_name.replace("/", "--")
            cache_path = os.path.join(self.model_cache_dir, f"models--{cache_model_name}")
            
            if os.path.exists(cache_path):
                # Find snapshot in cache
                snapshots_dir = os.path.join(cache_path, "snapshots")
                if os.path.exists(snapshots_dir):
                    snapshots = [d for d in os.listdir(snapshots_dir) if os.path.isdir(os.path.join(snapshots_dir, d))]
                    if snapshots:
                        model_path = os.path.join(snapshots_dir, snapshots[0])
                        print(f"Loading from local cache: {model_path}")
                    else:
                        print(f"Error: Model cache found but no snapshots in {snapshots_dir}")
                        raise FileNotFoundError(f"No model snapshot found in {snapshots_dir}")
                else:
                    print(f"Error: Model cache structure invalid at {cache_path}")
                    raise FileNotFoundError(f"Invalid cache structure at {cache_path}")
            else:
                print(f"Error: Model not found at local path or cache")
                print(f"Local path: {self.model_name}")
                print(f"Cache: {cache_path}")
                raise FileNotFoundError(f"Model not found")
        
        # Load model from local path only (no Hugging Face download)
        self.model = SentenceTransformer(
            model_path,
            device=self.device
        )
        
        # Model properties
        self.max_seq_length = self.model.max_seq_length
        self.embedding_dim = self.model.get_sentence_embedding_dimension()
        
        print(f"Model loaded successfully!")
        print(f"  - Max sequence length: {self.max_seq_length}")
        print(f"  - Embedding dimension: {self.embedding_dim}")
    
    def encode(
        self,
        texts: Union[str, List[str]],
        batch_size: int = 32,
        show_progress_bar: bool = True,
        normalize_embeddings: bool = True,
        convert_to_numpy: bool = True
    ) -> Union[np.ndarray, torch.Tensor]:
        """
        Encode texts into embeddings.
        
        Args:
            texts: Single text string or list of texts
            batch_size: Batch size for encoding
            show_progress_bar: Whether to show progress bar
            normalize_embeddings: Whether to normalize embeddings (recommended for cosine similarity)
            convert_to_numpy: Whether to convert to numpy array
            
        Returns:
            Embeddings as numpy array or torch tensor
        """
        # Convert single text to list
        if isinstance(texts, str):
            texts = [texts]
        
        # Encode texts
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress_bar,
            normalize_embeddings=normalize_embeddings,
            convert_to_numpy=convert_to_numpy
        )
        
        return embeddings
    
    def get_embedding_dimension(self) -> int:
        """Get the dimension of embeddings."""
        return self.embedding_dim
    
    def get_max_seq_length(self) -> int:
        """Get the maximum sequence length."""
        return self.max_seq_length

