"""
load datasets from local storage
"""

import os
from typing import List, Dict, Optional, Union
from datasets import load_dataset, Dataset, load_from_disk
from tqdm import tqdm
from pathlib import Path

from src.utils import clean_text, chunk_text
from build.config import RAGConfig


class DatasetLoader:
    """load vn law datasets from local storage"""
    
    def __init__(self, cache_dir: Optional[str] = None):
        """init loader"""
        self.cache_dir = cache_dir or RAGConfig.DATASET_CACHE_DIR
        os.makedirs(self.cache_dir, exist_ok=True)
        self.corpus_dataset_name = RAGConfig.DATASET_CORPUS
        self.qa_dataset_name = RAGConfig.DATASET_QA
    
    def _get_local_path(self, dataset_name: str) -> str:
        """get local path for dataset"""
        # dataset_name is now a local directory name (not Hugging Face name)
        # just use it directly
        return os.path.join(self.cache_dir, dataset_name)
    
    def load_questions_and_corpus(self) -> Dataset:
        """load qa dataset from local storage"""
        local_path = self._get_local_path(self.qa_dataset_name)
        
        if os.path.exists(local_path) and os.path.isdir(local_path):
            print(f"Loading dataset from local: {local_path}")
            try:
                dataset = load_from_disk(local_path)
                print(f"Successfully loaded from local storage")
                return dataset
            except Exception as e:
                print(f"Error loading from local: {e}")
                raise
        
        print(f"Error: Dataset not found at {local_path}")
        raise FileNotFoundError(f"Dataset not found at {local_path}")
    
    def load_corpus(self) -> Dataset:
        """load corpus dataset from local storage"""
        local_path = self._get_local_path(self.corpus_dataset_name)
        
        if os.path.exists(local_path) and os.path.isdir(local_path):
            print(f"Loading dataset from local: {local_path}")
            try:
                dataset = load_from_disk(local_path)
                print(f"Successfully loaded from local storage")
                return dataset
            except Exception as e:
                print(f"Error loading from local: {e}")
                raise
        
        print(f"Error: Dataset not found at {local_path}")
        raise FileNotFoundError(f"Dataset not found at {local_path}")
    
    def extract_corpus_texts(self, dataset: Dataset, split: str = "train") -> List[Dict[str, str]]:
        """extract texts from dataset"""
        texts = []
        
        # get split data
        if hasattr(dataset, 'keys') and split in dataset:
            data = dataset[split]
        else:
            data = dataset.get(split, dataset) if hasattr(dataset, 'get') else dataset
        
        print(f"Extracting texts from {len(data)} items...")
        
        for idx, item in enumerate(tqdm(data, desc="Extracting texts")):
            # try common field names
            text = item.get('text') or item.get('content') or item.get('document')
            doc_id = item.get('id') or item.get('doc_id') or f"doc_{idx}"
            
            if text:
                text = clean_text(str(text))
                if text and len(text.strip()) > 10:
                    texts.append({
                        'id': str(doc_id),
                        'text': text,
                        'source': 'corpus'
                    })
        
        print(f"Extracted {len(texts)} texts")
        return texts
    
    def extract_qa_pairs(self, dataset: Dataset, split: str = "train") -> List[Dict[str, str]]:
        """extract qa pairs from dataset"""
        qa_pairs = []
        
        # get split data
        if hasattr(dataset, 'keys') and split in dataset:
            data = dataset[split]
        else:
            data = dataset.get(split, dataset) if hasattr(dataset, 'get') else dataset
        
        print(f"Extracting Q&A pairs from {len(data)} items...")
        
        for idx, item in enumerate(tqdm(data, desc="Extracting Q&A pairs")):
            # try common field names
            question = item.get('question') or item.get('q')
            answer = item.get('answer') or item.get('a') or item.get('text')
            doc_id = item.get('id') or item.get('question_id') or f"qa_{idx}"
            
            if question and answer:
                question = clean_text(str(question))
                answer = clean_text(str(answer))
                
                if question and answer and len(question.strip()) > 5 and len(answer.strip()) > 10:
                    qa_pairs.append({
                        'id': str(doc_id),
                        'question': question,
                        'answer': answer,
                        'source': 'qa'
                    })
        
        print(f"Extracted {len(qa_pairs)} Q&A pairs")
        return qa_pairs
    
    def prepare_corpus_for_indexing(
        self, 
        max_chunk_length: int = 512,
        chunk_overlap: int = 50
    ) -> List[Dict[str, Union[str, int]]]:
        """prepare corpus for indexing, load both datasets and combine"""
        all_documents = []
        char_limit = max_chunk_length * 4
        
        # load corpus dataset
        print("Processing corpus dataset...")
        try:
            corpus_dataset = self.load_corpus()
            corpus_texts = self.extract_corpus_texts(corpus_dataset)
            
            for doc in corpus_texts:
                text = doc['text']
                doc_id = doc['id']
                
                if len(text) > char_limit:
                    chunks = chunk_text(text, char_limit, chunk_overlap * 4)
                    for chunk_idx, chunk in enumerate(chunks):
                        all_documents.append({
                            'id': f"{doc_id}_chunk_{chunk_idx}",
                            'text': chunk,
                            'source': doc['source'],
                            'chunk_index': chunk_idx,
                            'original_id': doc_id
                        })
                else:
                    all_documents.append({
                        'id': doc_id,
                        'text': text,
                        'source': doc['source'],
                        'chunk_index': 0,
                        'original_id': doc_id
                    })
        except Exception as e:
            print(f"Error loading corpus: {e}")
        
        # load qa dataset, use answers as corpus
        print("Processing Q&A dataset...")
        try:
            qa_dataset = self.load_questions_and_corpus()
            qa_pairs = self.extract_qa_pairs(qa_dataset)
            
            for qa in qa_pairs:
                answer = qa['answer']
                doc_id = qa['id']
                
                if len(answer) > char_limit:
                    chunks = chunk_text(answer, char_limit, chunk_overlap * 4)
                    for chunk_idx, chunk in enumerate(chunks):
                        all_documents.append({
                            'id': f"{doc_id}_chunk_{chunk_idx}",
                            'text': chunk,
                            'source': qa['source'],
                            'chunk_index': chunk_idx,
                            'original_id': doc_id
                        })
                else:
                    all_documents.append({
                        'id': doc_id,
                        'text': answer,
                        'source': qa['source'],
                        'chunk_index': 0,
                        'original_id': doc_id
                    })
        except Exception as e:
            print(f"Error loading Q&A: {e}")
        
        print(f"Total documents: {len(all_documents)}")
        return all_documents

