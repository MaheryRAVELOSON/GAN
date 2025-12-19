
import numpy as np
import cv2
import os
import pickle
import sys
import math

from VideoSkeleton import VideoSkeleton
from VideoReader import VideoReader
from Skeleton import Skeleton
from VideoSkeleton import combineTwoImages



class GenNeirest:
    """ class that Generate a new image from videoSke from a new skeleton posture
       Fonc generator(Skeleton)->Image
       Neirest neighbor method: it select the image in videoSke that has the skeleton closest to the skeleton
    """
    def __init__(self, videoSkeTgt):
        self.videoSkeletonTarget = videoSkeTgt

    def generate(self, ske):           
        """ generator of image from skeleton """
        distances = []
        for ske_data in self.videoSkeletonTarget.ske:
            ske_array = ske.__array__() # conversion du squelette d’entrée
            ske_data_array = ske_data.__array__()  # squelette du dataset
            dist = ske.distance(ske_data) # dist = np.linalg.norm(ske_array - ske_data_array)
            distances.append(dist)
        indice_min = np.argmin(distances) # indice de l’élément minimum
        valeur_min = distances[indice_min] # valeur minimum
        filename = self.videoSkeletonTarget.im[indice_min]
        print("Le filename : ", filename) # Exemple: taichi1/image0.jpg
        print("Le self.videoSkeletonTarget.path : ", self.videoSkeletonTarget.path)
        image = cv2.imread(self.videoSkeletonTarget.path + "/" + filename)
        return image


"""
def main():
    import cv2
    from VideoSkeleton import VideoSkeleton
    from Skeleton import Skeleton

    # Charger la vidéo et créer le dataset
    video_path = "data/taichi1.mp4"   # chemin vers ta vidéo
    vs = VideoSkeleton(
        video_path,
        forceCompute=True,   # recalculer même si le .pkl existe
        modFrame=100,        # ne prendre qu'une frame sur 100
        newVideoWidth=500,
        isCrop=True
    )

    # Créer le générateur
    gen = GenNeirest(vs)

    # Choisir un squelette test
    test_ske = vs.ske[0] # On peut utiliser le premier squelette du dataset

    # Générer l'image correspondante
    image = gen.generate(test_ske)

    # === Création de l’image squelette (côté droit) ===
    empty = np.zeros((vs.ske_height_crop, vs.ske_width_crop, 3), dtype=np.uint8)
    test_ske.draw(empty)   # dessine le squelette dans "empty"

    result = combineTwoImages(image, empty) # Combinaison des deux images

    # Affichage
    cv2.imshow("Image + Skeleton", result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# Appel du main si le fichier est exécuté directement
if __name__ == "__main__":
    main()

"""