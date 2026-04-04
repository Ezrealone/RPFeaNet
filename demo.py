import os
import yaml
from pathlib import Path
from PIL import Image
import numpy as np
import h5py
import shutil
import SimpleITK as sitk
import torch
import cv2
import time
from sklearn.model_selection import train_test_split
#from thop import profile, clever_format
from model2 import ImageSegmentation
from torchinfo import summary
import dataset_tools as dtools
from dataset import FullDataset,CAMUSDataset,JNUIFMDataset
from torch.utils.data import DataLoader



if __name__ == '__main__':
    dataset = JNUIFMDataset('/data/Student-24/MaXiao/Image-segmentation/dataset/JNU-IFM/image_mha','/data/Student-24/MaXiao/Image-segmentation/dataset/JNU-IFM/label_mha',256, mode='train')
    dataloader = DataLoader(dataset, batch_size=1, shuffle=True, num_workers=8, pin_memory=True, drop_last=True)
    for i, batch in enumerate(dataloader):
        x = batch['image']
        target = batch['label'] #* 255
        #print(x.shape)
        #print(target.shape)
        #print(torch.max(x),torch.min(x))
        #print(torch.max(target),torch.min(target))
        break

    

    