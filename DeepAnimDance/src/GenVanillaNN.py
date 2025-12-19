import numpy as np
import cv2
import os
import pickle
import sys
import math

from PIL import Image
import matplotlib.pyplot as plt
from torchvision.io import read_image

import torch.nn as nn
import torch.nn.functional as F
import torch
from torch.utils.data import Dataset
from torchvision import transforms

#from tensorboardX import SummaryWriter

from VideoSkeleton import VideoSkeleton
from VideoReader import VideoReader
from Skeleton import Skeleton

torch.set_default_dtype(torch.float32)


class SkeToImageTransform:
    def __init__(self, image_size):
        self.imsize = image_size

    def __call__(self, ske):
        #image = Image.new('RGB', (self.imsize, self.imsize), (255, 255, 255))
        image = white_image = np.ones((self.imsize, self.imsize, 3), dtype=np.uint8) * 255
        ske.draw(image)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        # cv2.imshow('Image', image)
        # key = cv2.waitKey(-1)
        return image



class VideoSkeletonDataset(Dataset):
    def __init__(self, videoSke, ske_reduced, source_transform=None, target_transform=None):
        """ videoSkeleton dataset: 
                videoske(VideoSkeleton): video skeleton that associate a video and a skeleton for each frame
                ske_reduced(bool): use reduced skeleton (13 joints x 2 dim=26) or not (33 joints x 3 dim = 99)
        """
        self.videoSke = videoSke
        self.source_transform = source_transform
        self.target_transform = target_transform
        self.ske_reduced = ske_reduced
        print("VideoSkeletonDataset: ",
              "ske_reduced=", ske_reduced, "=(", Skeleton.reduced_dim, " or ",Skeleton.full_dim,")" )


    def __len__(self):
        return self.videoSke.skeCount()


    def __getitem__(self, idx):
        # prepreocess skeleton (input)
        reduced = True
        ske = self.videoSke.ske[idx]
        ske = self.preprocessSkeleton(ske)
        # prepreocess image (output)
        image = Image.open(self.videoSke.imagePath(idx))
        if self.target_transform:
            image = self.target_transform(image)
        return ske, image

    
    def preprocessSkeleton(self, ske):
        if self.source_transform:
            ske = self.source_transform(ske)
        else:
            ske = torch.from_numpy( ske.__array__(reduced=self.ske_reduced).flatten() )
            ske = ske.to(torch.float32)
            ske = ske.reshape( ske.shape[0],1,1)
        return ske


    def tensor2image(self, normalized_image):
        # Déplacer le tenseur sur CPU avant conversion
        numpy_image = normalized_image.detach().cpu().numpy()
        
        # Réorganiser les dimensions (C, H, W) en (H, W, C)
        numpy_image = np.transpose(numpy_image, (1, 2, 0))
        
        # passage à des images cv2 pour affichage
        numpy_image = cv2.cvtColor(np.array(numpy_image), cv2.COLOR_RGB2BGR)
        
        denormalized_image = numpy_image * np.array([0.5, 0.5, 0.5]) + np.array([0.5, 0.5, 0.5])
        denormalized_output = denormalized_image * 1
        return denormalized_output





def init_weights(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find('BatchNorm') != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)




class GenNNSke26ToImage(nn.Module):
    """ class that Generate a new image from videoSke from a new skeleton posture
       Fonc generator(Skeleton_dim26)->Image
    """
    def __init__(self):
        super().__init__()
        self.input_dim = Skeleton.reduced_dim #Skeleton.reduced_dim = 26 (13 joints × 2 coordonnées).
        self.model = nn.Sequential(
            # =========================
            # Partie "MLP" (vecteur)
            # =========================

            # (batch, 26, 1, 1) → (batch, 128, 1, 1)
            nn.Conv2d(26, 128, kernel_size=1),
            nn.ReLU(True),

            # (batch, 128, 1, 1) → (batch, 256, 1, 1)
            nn.Conv2d(128, 256, kernel_size=1),
            nn.BatchNorm2d(256),
            nn.ReLU(True),

            # =========================
            # Upsampling vers image
            # =========================

            # (batch, 256, 1, 1) → (batch, 256, 4, 4)
            nn.ConvTranspose2d(256, 256, kernel_size=4, stride=1, padding=0),
            nn.BatchNorm2d(256),
            nn.ReLU(True),

            # (batch, 256, 4, 4) → (batch, 128, 8, 8)
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(True),

            # (batch, 128, 8, 8) → (batch, 64, 16, 16)
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(True),

            # (batch, 64, 16, 16) → (batch, 32, 32, 32)
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(True),

            # =========================
            # Sortie RGB
            # =========================

            # (batch, 32, 32, 32) → (batch, 3, 64, 64)
            nn.ConvTranspose2d(32, 3, kernel_size=4, stride=2, padding=1),

            # Sortie entre [-1, 1]
            nn.Tanh()
        )
        print(self.model)
    
    def forward(self, z):
        img = self.model(z)
        return img


class GenNNSkeImToImage(nn.Module):
    """ class that Generate a new image from from THE IMAGE OF the new skeleton posture
       SkeletonImage is an image with the skeleton drawed on it
       Fonc generator(SkeletonImage)->Image
    """

    def __init__(self):
        super().__init__()
        self.input_dim = Skeleton.reduced_dim
        self.model = nn.Sequential(
            # =========================
            # ENCODEUR (réduction)
            # =========================

            # (batch, 3, 64, 64) → (batch, 64, 32, 32)
            nn.Conv2d(3, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(True),

            # (batch, 64, 32, 32) → (batch, 128, 16, 16)
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(True),

            # (batch, 128, 16, 16) → (batch, 256, 8, 8)
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(True),

            # =========================
            # DÉCODEUR (agrandissement)
            # =========================

            # (batch, 256, 8, 8) → (batch, 128, 16, 16)
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(True),

            # (batch, 128, 16, 16) → (batch, 64, 32, 32)
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(True),

            # (batch, 64, 32, 32) → (batch, 3, 64, 64)
            nn.ConvTranspose2d(64, 3, kernel_size=4, stride=2, padding=1),

            # Sortie normalisée entre [-1, 1]
            nn.Tanh()
        )

        print(self.model)

    def forward(self, z):
        img = self.model(z)
        return img






class GenVanillaNN():
    """ class that Generate a new image from a new skeleton posture
        Fonc generator(Skeleton)->Image
    """
    def __init__(self, videoSke, loadFromFile=False, optSkeOrImage=1):
        image_size = 64
        '''if optSkeOrImage==1:        # skeleton_dim26 to image
            self.netG = GenNNSke26ToImage()
            src_transform = transforms.Compose([ SkeToImageTransform(image_size),
                                                transforms.ToTensor(),
                                                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
        else:                       # skeleton_image to image
            self.netG = GenNNSkeImToImage()
            src_transform = transforms.Compose([ SkeToImageTransform(image_size),
                                                 transforms.ToTensor(),
                                                 transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
                                                 ])
            self.filename = 'data/Dance/DanceGenVanillaFromSkeim.pth'
        '''
        #---------- GPU ou CPU
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        #----------
        if optSkeOrImage==1:        # skeleton_dim26 to image
            self.netG = GenNNSke26ToImage() #GPU
            # juste convertir le vecteur en tenseur
            src_transform = transforms.Lambda(lambda ske: torch.from_numpy(ske.__array__(reduced=True).flatten()).float().reshape(-1,1,1))
            self.filename = 'data/Dance/DanceGenVanillaFromSke26.pth'
        else:                       # skeleton_image to image
            self.netG = GenNNSkeImToImage()
            src_transform = transforms.Compose([
                SkeToImageTransform(image_size),
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
            ])
            self.filename = 'data/Dance/DanceGenVanillaFromSkeim.pth'
        #------- GPU
        self.netG.to(self.device)
        #-------

        tgt_transform = transforms.Compose([
                            transforms.Resize(image_size),
                            transforms.CenterCrop(image_size),
                            transforms.ToTensor(),
                            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
                            # [transforms.Resize((64, 64)),
                            # transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
                            ])
                            # ouput image (target) are in the range [-1,1] after normalization
        self.dataset = VideoSkeletonDataset(videoSke, ske_reduced=True, target_transform=tgt_transform, source_transform=src_transform)
        self.dataloader = torch.utils.data.DataLoader(
            dataset=self.dataset, 
            batch_size=16, 
            shuffle=True,
            pin_memory=True) #pour le gpu
        if loadFromFile and os.path.isfile(self.filename):
            print("GenVanillaNN: Load=", self.filename)
            print("GenVanillaNN: Current Working Directory: ", os.getcwd())
            self.netG = torch.load(self.filename, weights_only=False, map_location=self.device)
        self.netG = self.netG.to(self.device)


    def train(self, n_epochs=20):
        # Envoyer les batchs sur le GPU
        for i, (ske, img_real) in enumerate(self.dataloader):
            ske = ske.to(self.device)
            img_real = img_real.to(self.device)
        #-------

        # Met le réseau en mode entraînement
        self.netG.train()

        # Initialisation des poids (optionnel mais conseillé)
        self.netG.apply(init_weights)

        # Optimiseur
        optimizer = torch.optim.Adam(self.netG.parameters(), lr=2e-4, betas=(0.5, 0.999))

        # Fonction de perte (régression image)
        criterion = nn.MSELoss()

        print("=== Start training ===")

        for epoch in range(n_epochs):
            epoch_loss = 0.0

            for i, (ske, img_real) in enumerate(self.dataloader):
                # ske : (batch, 26, 1, 1) OU (batch, 3, 64, 64)
                # img_real : (batch, 3, 64, 64)

                # Envoyer les tenseurs sur le GPU
                ske = ske.to(self.device)
                img_real = img_real.to(self.device)

                # Remise à zéro des gradients
                optimizer.zero_grad()

                # Génération de l'image
                img_fake = self.netG(ske)

                # Calcul de la loss
                loss = criterion(img_fake, img_real)

                # Backpropagation
                loss.backward()

                # Mise à jour des poids
                optimizer.step()

                epoch_loss += loss.item()

            print(f"Epoch [{epoch+1}/{n_epochs}] - Loss: {epoch_loss/len(self.dataloader):.6f}")

        # Sauvegarde du modèle entraîné
        os.makedirs(os.path.dirname(self.filename), exist_ok=True)
        torch.save(self.netG, self.filename)
        print("Model saved to:", self.filename)



    def generate(self, ske):
        """ generator of image from skeleton """
        self.netG.eval()           
        with torch.no_grad():     
            # Préparer le squelette
            ske_t = self.dataset.preprocessSkeleton(ske)
            
            # Faire un batch avec un seul élément
            ske_t_batch = ske_t.unsqueeze(0)        # make a batch

            # Envoyer le squelette sur le GPU
            ske_t_batch = ske_t_batch.to(self.device)
            #--------
            
            # Passer dans le réseau pour générer l'image normalisée
            normalized_output = self.netG(ske_t_batch)
            
            # Convertir le tenseur en image exploitable
            res = self.dataset.tensor2image(normalized_output[0])       # get image 0 from the batch
            
        # Retourner l'image finale
        return res




if __name__ == '__main__':
    force = False
    optSkeOrImage = 2           # use as input a skeleton (1) or an image with a skeleton drawed (2)
    n_epoch = 1000  # 200
    train = 1 #False
    #train = True

    if len(sys.argv) > 1:
        filename = sys.argv[1]
        if len(sys.argv) > 2:
            force = sys.argv[2].lower() == "true"
    else:
        filename = "data/taichi1.mp4"
    print("GenVanillaNN: Current Working Directory=", os.getcwd())
    print("GenVanillaNN: Filename=", filename)
    print("GenVanillaNN: Filename=", filename)

    targetVideoSke = VideoSkeleton(filename)

    if train:
        # Train
        gen = GenVanillaNN(targetVideoSke, loadFromFile=False, optSkeOrImage=optSkeOrImage)   # do not load from file
        gen.train(n_epoch)
    else:
        gen = GenVanillaNN(targetVideoSke, loadFromFile=True, optSkeOrImage=optSkeOrImage)    # load from file        


    # Test with a second video
    for i in range(targetVideoSke.skeCount()):
        image = gen.generate( targetVideoSke.ske[i] )
        #image = image*255
        nouvelle_taille = (256, 256) 
        image = cv2.resize(image, nouvelle_taille)
        cv2.imshow('Image', image)
        key = cv2.waitKey(-1)
