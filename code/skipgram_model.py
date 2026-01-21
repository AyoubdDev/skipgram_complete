"""
Modèle Skip-gram
"""

import torch
import torch.nn as nn
import torch.optim as optim
from collections import Counter
import numpy as np

class SkipGramDataset:
    def __init__(self, text, window_size=2):
        self.text = text
        self.window_size = window_size
        self.vocab, self.word_to_idx, self.idx_to_word = self.build_vocab()
        self.data = self.generate_skipgram_pairs()
    
    def build_vocab(self, min_freq=1):
        words = self.text.split()
        word_counts = Counter(words)
        
        vocab = [word for word, count in word_counts.items() if count >= min_freq]
        word_to_idx = {word: idx for idx, word in enumerate(vocab)}
        idx_to_word = {idx: word for word, idx in word_to_idx.items()}
        
        return vocab, word_to_idx, idx_to_word
    
    def generate_skipgram_pairs(self):
        pairs = []
        words = self.text.split()
        
        for i, target_word in enumerate(words):
            if target_word not in self.word_to_idx:
                continue
                
            start = max(0, i - self.window_size)
            end = min(len(words), i + self.window_size + 1)
            
            for j in range(start, end):
                if j != i and words[j] in self.word_to_idx:
                    pairs.append((target_word, words[j]))
        
        return pairs
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        target_word, context_word = self.data[idx]
        return self.word_to_idx[target_word], self.word_to_idx[context_word]

class SkipGramModel(nn.Module):
    def __init__(self, vocab_size, embedding_dim=100):
        super(SkipGramModel, self).__init__()
        self.embeddings = nn.Embedding(vocab_size, embedding_dim)
        self.embeddings.weight.data.uniform_(-0.1, 0.1)
    
    def forward(self, word_idx):
        return self.embeddings(word_idx)
    
    def get_all_embeddings(self):
        return self.embeddings.weight.data.cpu().numpy()