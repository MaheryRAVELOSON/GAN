
# Tutorial

This lab (Pratical Work/tutorial/TP) is for Master student of the course "Machine Learning and Images".

From a video of a source person and another of a person, the objective is to generate a new video of the targeted person performing the same movements as the source. We test several NN than learn how to generate images of the targeted person according to a skeleton pose.

[See the course main page with the description of this tutorial/TP](http://alexandre.meyer.pages.univ-lyon1.fr/m2-apprentissage-profond-image/am/tp_dance/)


# Démonstration de Génération de Danse

Ce dépôt montre comment générer des animations de danse à l'aide de différents modèles de réseaux neuronaux. Le projet inclut des méthodes basées sur la recherche du voisin le plus proche, des réseaux neuronaux classiques (vanilla) et des GAN pour produire des images d’un personnage dansant à partir de postures squelettiques.

## Fonctionnalités
- Entraîner des modèles sur des jeux de données.
- Générer des animations de danse à partir de modèles pré-entraînés.
- Comparer différentes méthodes de génération : voisin le plus proche, réseaux neuronaux classiques et GAN.

## Prérequis
- Python 3.8 ou plus
- PyTorch
- OpenCV
- NumPy
- Matplotlib
- PIL
- torchvision

## contenu du fichier requirements
- numpy
- opencv-python
- torch
- torchvision
- mediapipe==0.10.14
- tensorboard

## Les commandes à faire pour le GPU
- pip uninstall torch torchvision torchaudio -y
- pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

## Commandes pour Utiliser les Générateurs

### 1. Voisin le Plus Proche (Nearest Neighbor)
Cette méthode ne nécessite pas d’entraînement.

```bash
cd DeepAnimDance
mettre le variable GEN_TYPE = 1 dans le main de DanceDemo.py
python ./src/DanceDemo.py
```

### 2. Vanilla Neural Network (Vanilla NN)
Pour entraîner le réseau Vanilla NN à générer des images à partir de squelettes :

```bash
mettre le variable "optSkeOrImage" à 1
cd DeepAnimDance
python ./src/GenVanillaNN.py
mettre le variable "optSkeOrImage" à 2
python ./src/GenVanillaNN.py
mettre le variable GEN_TYPE = 2 dans le main de DanceDemo.py
python ./src/DanceDemo.py
```

### 1. GAN
Pour entraîner le réseau GAN à générer des images à partir de squelettes :

```bash
cd DeepAnimDance
python ./src/GenGAN.py
mettre le variable GEN_TYPE = 4 dans le main de DanceDemo.py
python ./src/DanceDemo.py