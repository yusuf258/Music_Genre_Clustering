# Music Genre Clustering | Unsupervised Learning

Unsupervised clustering pipeline combining K-Means and a Deep Learning Autoencoder to segment songs by acoustic characteristics, with 2D latent space visualization.

## Problem Statement
Group songs into meaningful clusters based on acoustic features (tempo, energy, danceability, valence, etc.) — without using genre labels — to discover natural musical patterns.

## Dataset
| Attribute | Detail |
|---|---|
| File | `Spotify-2000.csv` |
| Records | 1,994 songs |
| Features | 11 numeric acoustic features |
| Key Features | Tempo, Energy, Valence, Danceability, Loudness, Acousticness, Speechiness |

## Methodology
1. **EDA & Visualization** — Feature distributions, correlation heatmap, pairplots
2. **Preprocessing** — `StandardScaler` normalization
3. **Optimal Cluster Selection** — Elbow method + Silhouette Score
4. **K-Means Clustering** — `n_clusters=5`, Silhouette Score = 0.1413
5. **Autoencoder** — `encoding_dim=2` for 2D latent space representation
6. **Cluster Visualization** — 2D scatter plot of Autoencoder latent embeddings colored by cluster
7. **Cluster Profiling** — Mean acoustic feature values per cluster

## Results
| Model | Clusters | Silhouette Score |
|---|---|---|
| **K-Means** | 5 | **0.1413** |
| **Autoencoder** | encoding_dim = 2 | 2D latent visualization |

> Silhouette Score of 0.1413 indicates overlapping cluster boundaries — acoustic features alone provide moderate separability for genre-like groupings.

## Technologies
`Python` · `scikit-learn` · `TensorFlow/Keras` · `Pandas` · `NumPy` · `Seaborn` · `Matplotlib` · `joblib`

## File Structure
```
19_Music_Genre_Clustering/
├── project_notebook.ipynb   # Main notebook
├── Spotify-2000.csv         # Dataset
└── models/                  # Saved Autoencoder and KMeans models
```

## How to Run
```bash
cd 19_Music_Genre_Clustering
jupyter notebook project_notebook.ipynb
```
