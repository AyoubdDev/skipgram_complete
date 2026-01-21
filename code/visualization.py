"""
Fonctions de visualisation ACP
"""

import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import numpy as np

def visualize_with_pca(embeddings, dataset, n_components=2, save_path=None):
    """
    Visualise les embeddings avec ACP
    """
    pca = PCA(n_components=n_components)
    embeddings_2d = pca.fit_transform(embeddings)
    
    plt.figure(figsize=(12, 10))
    
    for i, word in enumerate(dataset.vocab):
        x, y = embeddings_2d[i]
        plt.scatter(x, y, alpha=0.8, s=100)
        plt.text(x + 0.01, y + 0.01, word, fontsize=10, alpha=0.8)
    
    plt.title("Visualisation ACP des Embeddings Skip-gram", fontsize=14)
    plt.xlabel("Composante Principale 1", fontsize=12)
    plt.ylabel("Composante Principale 2", fontsize=12)
    plt.grid(True, alpha=0.3)
    
    explained_var = pca.explained_variance_ratio_
    plt.figtext(0.15, 0.02, f"Variance expliquée: {sum(explained_var):.1%}", 
                fontsize=10, style='italic')
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Visualisation sauvegardée: {save_path}")
    
    plt.show()
    
    return embeddings_2d