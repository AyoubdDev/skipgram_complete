"""
Fonctions de clustering avec similarité cosinus
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize

def perform_clustering(embeddings, dataset, n_clusters=None, save_path="../results/clusters.png"):
    """
    Applique k-means avec normalisation pour similarité cosinus
    """
    # Normalisation pour similarité cosinus
    embeddings_norm = normalize(embeddings)
    
    # Méthode du coude si n_clusters non spécifié
    if n_clusters is None:
        print("Détermination du nombre optimal de clusters...")
        inertias = []
        max_clusters = min(10, len(embeddings)//2)
        
        for k in range(2, max_clusters + 1):
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            kmeans.fit(embeddings_norm)
            inertias.append(kmeans.inertia_)
        
        # Sauvegarder graphique du coude
        plt.figure(figsize=(8, 6))
        plt.plot(range(2, max_clusters + 1), inertias, 'bo-')
        plt.xlabel('Nombre de clusters')
        plt.ylabel('Inertie')
        plt.title('Méthode du coude pour k optimal')
        plt.grid(True)
        plt.savefig("../results/elbow_method.png", dpi=300)
        plt.show()
        
        # Demander à l'utilisateur
        n_clusters = int(input("Nombre de clusters (basé sur le graphique): "))
    
    # Clustering
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(embeddings_norm)
    
    # Interprétation
    print("\n" + "="*50)
    print("INTERPRÉTATION DES CLUSTERS")
    print("="*50)
    
    for cluster_id in range(n_clusters):
        cluster_words = [dataset.vocab[i] for i, c in enumerate(clusters) if c == cluster_id]
        print(f"\nCluster {cluster_id} ({len(cluster_words)} mots):")
        print(f"  {', '.join(cluster_words)}")
    
    # Visualisation
    visualize_clusters(embeddings, dataset, clusters, save_path)
    
    return clusters

def visualize_clusters(embeddings, dataset, clusters, save_path):
    """
    Visualise les clusters
    """
    from sklearn.decomposition import PCA
    
    pca = PCA(n_components=2)
    embeddings_2d = pca.fit_transform(embeddings)
    
    plt.figure(figsize=(14, 10))
    colors = plt.cm.tab10(np.linspace(0, 1, len(set(clusters))))
    
    for i, (word, cluster_id) in enumerate(zip(dataset.vocab, clusters)):
        x, y = embeddings_2d[i]
        plt.scatter(x, y, color=colors[cluster_id], s=100, alpha=0.7)
        plt.text(x + 0.02, y + 0.02, word, fontsize=10)
    
    plt.title(f"Clustering des mots ({len(set(clusters))} groupes)", fontsize=14)
    plt.xlabel("Composante Principale 1", fontsize=12)
    plt.ylabel("Composante Principale 2", fontsize=12)
    plt.grid(True, alpha=0.3)
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"\nVisualisation des clusters sauvegardée: {save_path}")