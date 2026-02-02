# Traducteur Transformer IA

## File Tree

- main.py (commenté) : le code pour entrainer le modèle (sur 10h)
- grid.py (non commenté) : le code du main modifié pour chercher les meilleurs hyperparamètres
- test.ipynb (non commenté) : un notebook pour essayer le meilleur modèle
- utils.py (commenté) : les fonctions réutilisées

- dataset.sh : télécharge le bon dataset au bon endroit

- gridv1 : le premier grid search 
- gridv2 : le deuxième grid search (pour consolider les premiers résultats)

- bert2bertv1 : le premier modèle de 10h d'entrainement (le plus nul)
- bert2bertv2 : le deuxième modèle de 10h d'entrainement (meilleur)

## Pour Setup

- avoir `python` d'installé (obvious)
- avoir `uv` d'installé
- lancer `uv sync`

## Pour tester le modèle

Lancer le notebook.

On pourra jongler entre le dernier et le meilleur checkpoint, ou entre le premier et le dernier modèle.

## Pour entrainer le modèle (GLHF)

- Avoir un gros PC (une 4060 Ti 16GB au minimum)
- modifier les paramètres dans main.py (si nécessaire)
- lancer `uv run main.py`