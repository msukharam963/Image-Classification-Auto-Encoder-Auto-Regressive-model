import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torchvision.utils import save_image
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import torchvision.utils as vutils

import imageio

from torch.autograd import Variable

import time

from torch.cuda.amp import autocast, GradScaler

import torchvision
import sys

from torch.distributions.normal import Normal
import torch.distributions as dist

from torch.cuda.amp import autocast, GradScaler


torch.set_printoptions(precision=4)
torch.set_printoptions(sci_mode=False)
torch.set_printoptions(threshold=999999999999999)
torch.set_printoptions(linewidth=200)

import math



def make_grid_plus(imgs, nrow=8, padding=1, border=1, bordercolor=0.5, normalize=True):

    imgs_pad = F.pad(imgs, (border, border, border, border), mode='constant', value=bordercolor)
    showimg = vutils.make_grid(imgs_pad.detach().cpu(), padding=padding,normalize=normalize, nrow = nrow)
    
    return showimg.detach().cpu().permute(1, 2, 0).numpy()



class Network(nn.Module):
    def __init__(self):
        super(Network, self).__init__()
        
        # define your layes on here
        self.conv1 = nn.Conv2d(1, 6, kernel_size=5, stride=1, padding=2) # Input: 1 channel (grayscale), 6 output channels, 5x5 kernel
        self.pool1 = nn.AvgPool2d(kernel_size=2, stride=2) # Average pooling, 2x2 kernel, stride 2
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5) # Input: 6 channels, 16 output channels, 5x5 kernel
        self.pool2 = nn.AvgPool2d(kernel_size=2, stride=2)

        # Fully connected layers
        self.fc1 = nn.Linear(16 * 5 * 5, 120) # Input features: 16 channels * 5x5 feature map size after pooling
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10) # Output features: 10 (for 10 classes like MNIST digits)

    def forward(self, x):
        
        # Convolution + ReLU + Pooling
        x = F.relu(self.conv1(x))   # [B, 6, 28, 28]
        x = self.pool1(x)            # [B, 6, 14, 14]
        x = F.relu(self.conv2(x))   # [B, 16, 10, 10]
        x = self.pool2(x)           # [B, 16, 5, 5]

        # Flatten
        x = x.view(-1, 16 * 5 * 5) # [B, 400]

        # Fully connected layers
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        out = self.fc3(x)           # [B, 10]
        return out



def main(argc, argv):
    
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


    
    # working on a subset with 64 images is enough
    trainimgs = torch.load('C:/Users/msukh/Desktop/MMGRAD/MM811/Assignment 1/Code/Dataset/mnist_processed.pt')[:1024]
    trainlabs = torch.load('C:/Users/msukh/Desktop/MMGRAD/MM811/Assignment 1/Code/Dataset/mnist_processed_lab.pt') [:1024]


    # ###############################################
    # display images and labs
    showimg = make_grid_plus(trainimgs[:64])
    showlab = trainlabs[:64].reshape(8, 8)
    
    print(showlab)
    plt.imshow(showimg)
    plt.show()

    net = Network().to(device)
    optim_net = torch.optim.Adam(net.parameters(), lr=1e-3)
    loss_func = nn.CrossEntropyLoss()  #should use crossentropy loss because of logits

    batch_size = 8
    num_epochs = 100
    for epoch in range(num_epochs):

        torch.manual_seed(epoch)
        idx = torch.randperm(trainimgs.shape[0])

        for i in range(round(trainimgs.shape[0]/batch_size + 0.4999999999)):
            imgs = trainimgs[idx[i*batch_size:(i+1)*batch_size]].to(device)
            labs = trainlabs[idx[i*batch_size:(i+1)*batch_size]].to(device)

            prelabs = net(imgs)

            loss = loss_func(prelabs, labs)
            

            optim_net.zero_grad()
            loss.backward(retain_graph=True)
            optim_net.step()

        # ---- Compute accuracy after each epoch ----
        with torch.no_grad():  # Disable gradient computation for evaluation
            outputs = net(trainimgs.to(device))
            _, predicted = torch.max(outputs, 1)   # Take the class with highest logit
            correct = (predicted == trainlabs.to(device)).sum().item()
            accuracy = correct / trainlabs.shape[0] * 100
        
        # Print loss and accuracy
        print(f"Epoch [{epoch + 1}/{num_epochs}], Loss: {loss.item():.4f}, Accuracy: {accuracy:.2f}%")


if __name__ == '__main__':
    argc = len(sys.argv)
    argv = sys.argv
    main(argc, argv)










