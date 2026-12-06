# WWW 2025 MM-CTR Challenge — Solution Cascade (Task 1 & Task 2)

Solution complète pour la prédiction du taux de clic multimodal (**pCTR**) sur le jeu de données **MicroLens_1M_x2** (~1M utilisateurs, 91 718 vidéos, 6,15M interactions), respectant strictement la séparation hors-ligne / en ligne sans ensemble de modèles ni données externes.

## Architecture Globale

1. **Task 1 — Alignement Contrastif Multimodal (`MultimodalAligner`) :**
   - Fusion des représentations textuelles (`txt_emb_BERT`), visuelles (`img_emb_CLIPRN50`) et de popularité (`likes_level`, `views_level`) via un mécanisme de **Modality Gating** et une connexion résiduelle.
   - Entraînement par perte contrastive symétrique **InfoNCE** ($\tau = 0.1$) sur les paires de vidéos co-cliquées dans `hist_seq`, produisant des embeddings **128-d normalisés L2**.

2. **Task 2 — Modèle de Prédiction CTR (`MM_DCNv2_DIN`) :**
   - **Attention DIN** avec fonctions d'activation adaptatives **Dice**.
   - **Similarité Cosinus Explicite** : extraction de 4 indicateurs (moyenne, maximum, affinité sur les **5 derniers clics récents**, longueur normalisée de l'historique).
   - **CrossNetV2 (3 couches) + Deep MLP (`[1024, 512, 256]`)** avec `Dropout = 0.15` et normalisation `LayerNorm`.

## Résultats Expérimentaux (Validation Set — 340 220 échantillons)

| Étape | Modèle CTR | Embeddings (128-d) | Validation AUC | Validation LogLoss | Gain AUC |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **1. Baseline** | `DIN` | PCA brute initiale | `0.760270` | `0.429959` | — |
| **2. Task 1 seule** | `DIN` (fixe) | `MultimodalAligner` (InfoNCE) | `0.776237` | `0.418979` | `+0.015967` |
| **3. Task 1 & 2 (Final)** | **`MM_DCNv2_DIN`** | `MultimodalAligner` (InfoNCE) | **`0.784773`** | **`0.412637`** | **`+0.024503`** |
