# Projet Skip-gram: Embeddings, Visualisation et Clustering

## 📋 Informations
- **Étudiant:** Ayoub Hilali
- **Cours:** Apprentissage non supervisé & NLP
- **Professeur:** Zakariae EN-NAIMANI
- **Date:** 21/01/2026

## 🎯 Objectifs
1. Adapter l'architecture CBOW vers Skip-gram
2. Visualiser les embeddings avec ACP
3. Appliquer le clustering k-means avec similarité cosinus
4. Interpréter les groupes de mots sémantiques

## 📁 Structure du projet
Nom_Prenom_SkipGram_Project/
│
├── README.md # Ce fichier
├── requirements.txt # Dépendances Python
├── rapport.pdf # Rapport détaillé
│
├── code/ # Code source
│ ├── main.py # Point d'entrée
│ ├── skipgram_model.py # Modèle Skip-gram
│ ├── visualization.py # Visualisation ACP
│ └── clustering.py # Clustering k-means
│
├── notebooks/ # Notebooks Jupyter
│ └── analysis.ipynb # Analyse complète
│
├── data/ # Données (optionnel)
│ └── sample_text.txt
│
└── results/ # Résultats
├── acp_visualization.png
├── clusters.png
└── elbow_method.png

text

## 🚀 Installation et exécution

### Installation des dépendances
```bash
pip install -r requirements.txt
Exécution du projet
bash
cd code
python main.py
🔧 Détails techniques
1. Adaptation CBOW → Skip-gram
Inversion des paires (contexte→cible) → (cible→contexte)

Modification de l'architecture du modèle

Ajustement de la fonction objectif

2. Choix de la mesure de similarité
Pourquoi similarité cosinus et non distance euclidienne?

La similarité cosinus mesure l'angle entre vecteurs

Insensible à la norme (taille) des vecteurs

Plus adaptée aux espaces de grande dimension

Mieux capture la similarité sémantique

3. Normalisation pour k-means
python
from sklearn.preprocessing import normalize
embeddings_norm = normalize(embeddings)
# Cela rend la distance euclidienne ≈ similarité cosinus
📊 Résultats attendus
Embeddings de mots entraînés

Visualisation 2D avec ACP

Groupes de mots sémantiquement cohérents

Interprétation des clusters

📝 Rapport
Le rapport détaillé inclut:

Méthodologie complète

Analyse des résultats

Limitations et améliorations

Références bibliographiques

👥 Auteurs
Ayoub Hilali - Développement et analyse
