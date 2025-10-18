import os, sys, time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision.utils import save_image, make_grid
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import torchvision.utils as vutils 
from torch.autograd import Variable
from torch.cuda.amp import autocast, GradScaler
import torchvision
from torch.distributions.normal import Normal
import torch.distributions as dist
import numpy as np
import math 

# ======================================
# PSNR COMPUTATION FUNCTIONS (INTEGRATED)
# ======================================

def compute_psnr_torch(imgs, refs, maxval=255.0):
    psnr = 10 * torch.log10(maxval**2 / ((imgs - refs)**2).mean(dim=-1).mean(dim=-1).mean(dim=-1))
    return psnr

def compute_psnr_sigs(imgs, refs):
    """
    Compute PSNR for images normalized between -1 and 1.
    Converts to [0,255] range and computes per-image PSNR.
    """
    imgs_norm = imgs + 1.0
    refs_norm = refs + 1.0

    imgs_norm *= 0.5
    refs_norm *= 0.5

    imgs_norm *= 255.0
    refs_norm *= 255.0

    psnr_vals = compute_psnr_torch(imgs_norm, refs_norm)
    return psnr_vals

def compute_avg_psnr_dataset(net, images_tensor, device, batch_size=128):
    """
    Compute average PSNR over images_tensor (Tensor of shape [N, C, H, W] in [0,1])
    Uses compute_psnr_sigs (expects inputs in [-1,1]).
    """
    net.eval()
    total = 0.0
    count = 0
    with torch.no_grad():
        N = images_tensor.shape[0]
        for i in range(math.ceil(N / batch_size)):
            s = i * batch_size
            e = min((i + 1) * batch_size, N)
            batch = images_tensor[s:e].to(device)
            if batch.dim() == 3:
                batch = batch.unsqueeze(0)
            recs, logit, bits = net(batch)
            imgs_norm = batch * 2 - 1
            recs_norm = recs * 2 - 1
            psnr_vals = compute_psnr_sigs(recs_norm, imgs_norm)  # returns (B,)
            total += psnr_vals.sum().item()
            count += psnr_vals.numel()
    return (total / count) if count > 0 else 0.0

# ======================================
# IMAGE DISPLAY HELPERS
# ======================================
def make_grid_plus(imgs, nrow=8, padding=1, border=1, bordercolor=0.5, normalize=True):
    imgs_pad = F.pad(imgs, (border, border, border, border), mode='constant', value=bordercolor)
    showimg = vutils.make_grid(imgs_pad.detach().cpu(), padding=padding,normalize=normalize, nrow = nrow)
    return showimg.detach().cpu().permute(1, 2, 0).numpy()

def showMatrixImgs(imgs, gs):

    for p in range(len(imgs)):
        plt.subplot(gs[p//gs.ncols, p%gs.ncols])
        plt.imshow(imgs[p])
        plt.axis('off')

# ======================================
# BINARY AUTOENCODER MODEL
# ======================================
class BinaryAE(nn.Module):
    def __init__(self):
        super(BinaryAE, self).__init__()
        
        self.encoder = nn.Sequential(
           nn.Conv2d(1, 64, kernel_size=3, stride=2, padding=1),  # 28x28 -> 14x14
           nn.BatchNorm2d(64),nn.ReLU(True),
           nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1), # 14x14 -> 7x7
           nn.BatchNorm2d(128),nn.ReLU(True),
           nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1), # 7x7 -> 4x4
           nn.BatchNorm2d(256),nn.ReLU(True),
           nn.Conv2d(256, 512, kernel_size=3, stride=1, padding=1), # 4x4
           nn.BatchNorm2d(512),nn.ReLU(True),
           nn.Conv2d(512, 3, kernel_size=1, stride=1, padding = 0)  # 4x4
        )
        # Decoder
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(3, 512, kernel_size=1, stride=1, padding=0), # 4x4
            nn.BatchNorm2d(512),nn.ReLU(True),
            nn.ConvTranspose2d(512, 256, kernel_size=3, stride=1, padding=1), # 4x4
            nn.BatchNorm2d(256),nn.ReLU(True),
            nn.ConvTranspose2d(256,  128, kernel_size=3, stride=2, padding=1), # 4x4 -> 7x7
            nn.BatchNorm2d(128),nn.ReLU(True),
            nn.ConvTranspose2d(128, 64, kernel_size=3, stride=2, padding=1, output_padding=1), # 7x7 -> 14x14
            nn.BatchNorm2d(64),nn.ReLU(True),
            nn.ConvTranspose2d(64, 1, kernel_size=3, stride=2, padding=1, output_padding=1), # 14x14 -> 28x28
            nn.Sigmoid()   # output normalized between 0 and 1
        )

    def decode(self, x):
        return self.decoder(x)
    
    def encode(self, x):
        return self.encoder(x)

    def binarize(self, x):
        p = torch.sigmoid(x)
        hard = (p > 0.5).float()
        return hard + (p - p.detach())

    def forward(self, x):
        logit = self.encode(x)
        bits = self.binarize(logit)
        output = self.decode(bits)
        return output, logit, bits
    
# ======================================
# MAIN TRAINING FUNCTION
# ======================================

def extract_binary_codes(model, dataset, device):
    model.eval()
    all_bits = []
    with torch.no_grad():
        for imgs in dataset:
            imgs = imgs.unsqueeze(0).to(device)  # add batch dimension
            _, logit, bits = model(imgs)
            all_bits.append(bits.cpu())
    all_bits = torch.cat(all_bits, dim=0)
    return all_bits

def main(argc, argv):
    
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print("Using CUDA GPU")
    else:
        device = torch.device("cpu")
        print("Using CPU")

    trainimgs = torch.load("C:/Users/msukh/Desktop/MMGRAD/MM811/Assignment 1/Code/Dataset/mnist_processed.pt")[:256]
    showimg = make_grid_plus(trainimgs[:64])
    plt.imshow(showimg, cmap='gray') # Use a grayscale colormap for MNIST
    plt.show()


    net = BinaryAE().to(device)


    if os.path.exists('./net.pth'):
        try:
            state = torch.load('./net.pth', map_location=device)
            net.load_state_dict(state)
            print("Loaded ./net.pth")
        except Exception as e:
            print("Load failed:", e)
    else:
        print("No existing checkpoint found.") 

    optim_net = torch.optim.Adam(net.parameters(), lr=2e-3, weight_decay=1e-5)

    oldtime = 0
    batch_size = 128
    fig = plt.figure(figsize=(12, 4))
    gs = plt.GridSpec(1, 3)

    for epoch in range(1000):
        net.train()
        idx = torch.randperm(trainimgs.shape[0])

        for i in range(math.ceil(trainimgs.shape[0] / batch_size)):
            start_i = i * batch_size
            end_i = start_i + batch_size
            imgs = trainimgs[idx[start_i:end_i]].to(device)

            recs, logit, bits = net(imgs)

            loss = F.mse_loss(recs, imgs)

            optim_net.zero_grad()
            loss.backward()
            optim_net.step()
        
        # compute PSNR on the last training batch (quick) and average PSNR over entire train set
        net.eval()
        with torch.no_grad():
            imgs_norm = imgs * 2 - 1
            recs_norm = recs * 2 - 1
            psnr_last_batch = compute_psnr_sigs(recs_norm, imgs_norm).mean().item()
            avg_psnr = compute_avg_psnr_dataset(net, trainimgs, device, batch_size=batch_size)

        print(f"Epoch [{epoch + 1}/{1000}], loss: {loss.item():.4f}, PSNR_batch: {psnr_last_batch:.4f}, PSNR_avg: {avg_psnr:.4f}")

        if epoch % 100 == 0:
            torch.save(net.state_dict(), './net.pth')
            print("saving model complete")
            print("")
            curtime = time.time()
            t = curtime - oldtime
            print("processing time: ", t, "s |", t/60.0, "m |", t/3600, 'h')
            oldtime = time.time()
            print("")
            showlist = []
            showlist.append(make_grid_plus(recs[:64]))
            showlist.append(make_grid_plus(imgs[:64]))
            showlist.append(make_grid_plus(bits[:64, :3]))
            plt.clf(); showMatrixImgs(showlist, gs)
            plt.tight_layout(pad=1.2); plt.pause(0.1)
    
    # --- After training is complete or after loading the model ---
    print("Extracting binary latent representations...")
    binary_codes = extract_binary_codes(net, trainimgs, device)

    print("Binary codes shape:", binary_codes.shape)
    torch.save(binary_codes, "binary_latent_codes_1.pt")
    print("Saved binary latent representations to binary_latent_codes_1.pt")

if __name__ == '__main__':
    argc = len(sys.argv)
    argv = sys.argv
    main(argc, argv)


