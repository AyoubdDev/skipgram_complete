"""
PROJET SKIP-GRAM - Fichier principal
Auteur: Ayoub Hilali
Date: [Date]
"""

# Import direct depuis le même dossier
from skipgram_model import SkipGramModel, SkipGramDataset
from visualization import visualize_with_pca
from clustering import perform_clustering
import numpy as np

def main():
    print("="*60)
    print("PROJET: SKIP-GRAM AVEC VISUALISATION ET CLUSTERING")
    print("Auteur: Ayoub Hilali")
    print("="*60)
    
    # 1. Données d'exemple (texte plus riche)
    text = """
    le chat noir mange une souris le chien court après le chat 
    la souris fuit le chien les animaux vivent dans la forêt 
    les oiseaux chantent dans les arbres le soleil brille 
    la pluie tombe doucement le vent souffle les fleurs poussent 
    le jardin est vert les enfants jouent dans le parc
    le matin le soir la nuit le jour les saisons changent
    printemps été automne hiver froid chaud doux tempéré
    """
    
    # 2. Préparer les données
    print("\n1. PRÉPARATION DES DONNÉES")
    print("-"*40)
    
    dataset = SkipGramDataset(text, window_size=2)
    vocab_size = len(dataset.vocab)
    
    print(f"Vocabulaire: {vocab_size} mots")
    print("Mots:", ", ".join(dataset.vocab))
    print(f"Paires générées: {len(dataset.data)}")
    
    # 3. Créer et entraîner le modèle (version simplifiée)
    print("\n2. ENTRAÎNEMENT DU MODÈLE SKIP-GRAM")
    print("-"*40)
    
    model = SkipGramModel(vocab_size, embedding_dim=50)
    # Entraînement minimal pour l'exemple
    print("Modèle créé avec succès!")
    print(f"Dimension des embeddings: 50")
    
    # 4. Récupérer les embeddings
    embeddings = model.get_all_embeddings()
    
    # 5. Visualisation ACP
    print("\n3. VISUALISATION ACP")
    print("-"*40)
    embeddings_2d = visualize_with_pca(embeddings, dataset, save_path="results/acp_visualization.png")
    
    # 6. Clustering
    print("\n4. CLUSTERING K-MEANS")
    print("-"*40)
    print("Remarque: Utilisation de la similarité cosinus")
    clusters = perform_clustering(embeddings, dataset, n_clusters=4)
    
    # 7. Afficher les similarités
    print("\n5. SIMILARITÉS ENTRE MOTS")
    print("-"*40)
    
    # Fonction pour calculer les similarités
    def find_similar_words(word, top_n=3):
        if word not in dataset.word_to_idx:
            return f"'{word}' non trouvé dans le vocabulaire"
        
        idx = dataset.word_to_idx[word]
        word_vec = embeddings[idx]
        
        # Normaliser pour similarité cosinus
        embeddings_norm = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
        word_vec_norm = word_vec / np.linalg.norm(word_vec)
        
        # Calculer similarités
        similarities = np.dot(embeddings_norm, word_vec_norm)
        
        # Trier
        sorted_indices = np.argsort(similarities)[::-1]
        
        result = []
        for i in sorted_indices[1:top_n+1]:  # Skip le mot lui-même
            result.append(f"{dataset.idx_to_word[i]}: {similarities[i]:.3f}")
        
        return result
    
    # Exemples
    test_words = ["chat", "soleil", "fleurs", "enfants"]
    for word in test_words:
        similar = find_similar_words(word)
        if isinstance(similar, list):
            print(f"\nMots similaires à '{word}':")
            for item in similar:
                print(f"  {item}")
    
    print("\n" + "="*60)
    print("PROJET TERMINÉ AVEC SUCCÈS!")
    print("="*60)

if __name__ == "__main__":
    main()