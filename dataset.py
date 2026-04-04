import torchvision.transforms.functional as F
import numpy as np
import random
import torch
import os
from PIL import Image
from torchvision.transforms import InterpolationMode
from torch.utils.data import Dataset
from torchvision import transforms
import torch
from PIL import Image
import yaml
import h5py
import cv2
import SimpleITK as sitk
from sklearn.model_selection import train_test_split
np.set_printoptions(threshold=np.inf)

class ToTensor(object):

    def __call__(self, data):
        image, label = data['image'], data['label']
        #return {'image': F.to_tensor(image), 'label': torch.from_numpy(np.array(label))}
        return {'image': F.to_tensor(image), 'label': F.to_tensor(label)}


class Resize(object):

    def __init__(self, size):
        self.size = size

    def __call__(self, data):
        image, label = data['image'], data['label']

        return {'image': F.resize(image, self.size), 'label': F.resize(label, self.size, interpolation=InterpolationMode.BICUBIC)}


class RandomHorizontalFlip(object):
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, data):
        image, label = data['image'], data['label']

        if random.random() < self.p:
            return {'image': F.hflip(image), 'label': F.hflip(label)}

        return {'image': image, 'label': label}


class RandomVerticalFlip(object):
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, data):
        image, label = data['image'], data['label']

        if random.random() < self.p:
            return {'image': F.vflip(image), 'label': F.vflip(label)}

        return {'image': image, 'label': label}


class Normalize(object):
    def __init__(self, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]):
        self.mean = mean
        self.std = std

    def __call__(self, sample):
        image, label = sample['image'], sample['label']
        image = F.normalize(image, self.mean, self.std)
        return {'image': image, 'label': label}
    

class FullDataset(Dataset):
    def __init__(self, image_root, gt_root, size, mode):
        with open(image_root, 'r') as yaml_file:
            self.images = yaml.load(yaml_file, Loader=yaml.FullLoader)
        with open(gt_root, 'r') as yaml_file:
            self.gts = yaml.load(yaml_file, Loader=yaml.FullLoader)

        
        self.images = sorted(self.images)
        self.gts = sorted(self.gts)

        self.image_names = [img.split('/')[-1]  for img in self.images]
        # self.image_names = [img.split('_')[0] + '_' + img.split('_')[1]  for img in self.image_names]

        if mode == 'train':
            self.transform = transforms.Compose([
                Resize((size, size)),
                RandomHorizontalFlip(p=0.5),
                RandomVerticalFlip(p=0.5),
                ToTensor(),
                Normalize()
            ])
        else:
            self.transform = transforms.Compose([
                Resize((size, size)),
                ToTensor(),
                Normalize()
            ])

    def __getitem__(self, idx):
        image = self.rgb_loader(self.images[idx])
        label = self.binary_loader(self.gts[idx])

        data = {'image': image, 'label': label}
        data = self.transform(data)
        return self.image_names[idx], data

    def __len__(self):
        return len(self.images)

    def rgb_loader(self, path):
        with open(path, 'rb') as f:
            img = Image.open(f)
            return img.convert('RGB')

    def binary_loader(self, path):
        with open(path, 'rb') as f:
            img = Image.open(f)
            return img.convert('L')
        

class TestDataset:
    def __init__(self, image_root, gt_root, size):
        self.images = [image_root + f for f in os.listdir(image_root) if f.endswith('.jpg') or f.endswith('.png')]
        self.gts = [gt_root + f for f in os.listdir(gt_root) if f.endswith('.png')]
        self.images = sorted(self.images)
        self.gts = sorted(self.gts)
        self.transform = transforms.Compose([
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225])
        ])
        self.gt_transform = transforms.ToTensor()
        self.size = len(self.images)
        self.index = 0

    def load_data(self):
        image = self.rgb_loader(self.images[self.index])
        image = self.transform(image).unsqueeze(0)

        gt = self.binary_loader(self.gts[self.index])
        gt = np.array(gt)

        name = self.images[self.index].split('/')[-1]

        self.index += 1
        return image, gt, name

    def rgb_loader(self, path):
        with open(path, 'rb') as f:
            img = Image.open(f)
            return img.convert('RGB')

    def binary_loader(self, path):
        with open(path, 'rb') as f:
            img = Image.open(f)
            return img.convert('L')


class transtoimg(object):
    def __call__(self, sample):
        image, label = sample['image'], sample['label']
        # print(label.shape)
        # print(image.shape)
        image = (image * 255).astype(np.uint8)
        label = label.astype(np.uint8)
        
        image = Image.fromarray(image)
        label = Image.fromarray(np.squeeze(label))
        # label = Image.fromarray(label)
        
        return {'image': image, 'label': label}



class transtoimg_camus(object):
    def __call__(self, sample):
        image, label = sample['image'], sample['label']
        # print(label.shape)
        # print(image.shape)
        image = (image * 255).astype(np.uint8)
        label = label.astype(np.uint8)
        
        # image = Image.fromarray(image)
        # # label = Image.fromarray(np.squeeze(label))
        # print(label.shape)
        # label_img = Image.fromarray(label)
        # print(label_img)
        
        return {'image': image, 'label': label}

class CAMUSDataset(Dataset):
    def __init__(self, hdf_path, size,mode):
        f = h5py.File(hdf_path, "r")
        frames2ch = f["train 2ch frames"][:,:,:,:]
        masks2ch = f["train 2ch masks"][:,:,:,:]
        self.train_frames, self.test_frames, self.train_masks, self.test_masks = train_test_split(frames2ch, masks2ch)
        self.all_imagenames = [f"frame_{i:04d}" for i in range(len(frames2ch))]

        if mode == 'train':
            self.transform = transforms.Compose([
                transtoimg_camus(),
                # Resize((size, size)),
                # RandomHorizontalFlip(p=0.5),
                # RandomVerticalFlip(p=0.5),
                #ToTensor(),
                #Normalize()
            ])
        else:
            self.transform = transforms.Compose([
                transtoimg_camus(),
                # Resize((size, size)),
                ToTensor(),
                Normalize()
            ])

    def __getitem__(self, idx):
        image = self.train_frames[idx,:,:,:]
        label = self.train_masks[idx,:,:,:]
        h, w,c = label.shape
        label_single = np.squeeze(label)
         # 初始化4通道数组（float32类型，后续转uint8）
        label_4ch = np.zeros((4, h, w), dtype=np.float32)
        
        # 对每个类别生成对应的二值掩码通道
        for cls in range(4):  # 0,1,2,3 四个类别
            label_4ch[cls] = (label_single == cls).astype(np.float32)
        # print(label.shape)
        single_label = label_4ch.transpose(1, 2, 0)
        
        # print(single_label.shape)
        
        # 预处理：确保是单通道/灰度图，归一化到0-255

        # if single_label.max() > 1:  # 如果是0-255范围，直接用；如果是0-1，转255
        #     single_label = single_label.astype(np.uint8)
        # else:
        #     single_label = (single_label * 255).astype(np.uint8)
        # print(single_label.max())
        # print(single_label.min())
        # 保存为图片（两种方式选一种即可）
        # 方式1：用OpenCV保存（推荐，速度快）
        # save_path = os.path.join('./', f'label_idx_{idx}_sel_.png')
        # cv2.imwrite(save_path, single_label)
        # import time
        # time.sleep(500000)
        
        # 方式2：用PIL保存（兼容更多格式）
        # img = Image.fromarray(single_label, mode='L')  # 'L'表示灰度图
        # img.save(save_path)
        
        # print(f"Label已保存到: {save_path}")


        imagename = self.all_imagenames[idx]
        image = np.repeat(image, repeats=3, axis=-1)
        # print(image.shape,single_label.shape)
        data = {'image': image, 'label': single_label}
        data = self.transform(data)
        return imagename,data

    def __len__(self):
        return len(self.train_frames)

class CAMUSTestDataset(Dataset):
    def __init__(self, hdf_path, size,mode):
        f = h5py.File(hdf_path, "r")
        frames2ch = f["train 2ch frames"][:,:,:,:]
        masks2ch = f["train 2ch masks"][:,:,:,:]
        self.train_frames, self.test_frames, self.train_masks, self.test_masks = train_test_split(frames2ch, masks2ch)


        if mode == 'train':
            self.transform = transforms.Compose([
                transtoimg(),
                Resize((size, size)),
                RandomHorizontalFlip(p=0.5),
                RandomVerticalFlip(p=0.5),
                ToTensor(),
                Normalize()
            ])
        else:
            self.transform = transforms.Compose([
                transtoimg(),
                Resize((size, size)),
                ToTensor(),
                Normalize()
            ])

    def __getitem__(self, idx):
        image = self.test_frames[idx,:,:,:]
        label = self.test_masks[idx,:,:,:]
        image = np.repeat(image, repeats=3, axis=-1)

        data = {'image': image, 'label': label}
        data = self.transform(data)
        return data

    def __len__(self):
        return len(self.test_frames)

class JNUtranstoimg(object):
    def __call__(self, sample):
        image, label = sample['image'], sample['label']

        image = image.transpose((1,2,0))
        image = image.astype(np.uint8)
        label = label.astype(np.uint8)
        #print(image.shape,label.shape)
        image = Image.fromarray(image)
        label = Image.fromarray(label)
        
        return {'image': image, 'label': label}

class JNUIFMDataset(Dataset):
    def __init__(self, base_img_path,base_mask_path, size,mode):
        img_name = os.listdir(base_img_path)
        mask_name = os.listdir(base_mask_path)

        imgs,masks = [],[]
        for idx in range(len(img_name)):
            img_path = os.path.join(base_img_path,img_name[idx])
            mask_path = os.path.join(base_mask_path,mask_name[idx])
            image = sitk.GetArrayFromImage(sitk.ReadImage(img_path))  
            mask = sitk.GetArrayFromImage(sitk.ReadImage(mask_path))  
            imgs.append(image)
            masks.append(mask)

        self.train_imgs = imgs[:3600]
        self.train_masks = masks[:3600]
        self.test_imgs = imgs[3600:]
        self.test_masks = masks[3600:]

        if mode == 'train':
            self.transform = transforms.Compose([
                JNUtranstoimg(),
                Resize((size, size)),
                RandomHorizontalFlip(p=0.5),
                RandomVerticalFlip(p=0.5),
                ToTensor(),
                Normalize()
            ])
        else:
            self.transform = transforms.Compose([
                JNUtranstoimg(),
                Resize((size, size)),
                ToTensor(),
                Normalize()
            ])

    def __getitem__(self, idx):
        image = self.train_imgs[idx]
        label = self.train_masks[idx]
        # print(label.shape)
        h, w= label.shape
        label_single = np.squeeze(label)
         # 初始化3通道数组（float32类型，后续转uint8）
        label_3ch = np.zeros((3, h, w), dtype=np.float32)
        
        # 对每个类别生成对应的二值掩码通道
        for cls in range(3):  # 0,1,2 四个类别
            label_3ch[cls] = (label_single == cls).astype(np.float32)
        # print(label.shape)
        single_label = label_3ch.transpose(1, 2, 0)
        #print(single_label.shape,np.max(single_label))


        data = {'image': image, 'label': single_label}
        data = self.transform(data)
        return data

    def __len__(self):
        return len(self.train_imgs)


class JNUIFMTestDataset(Dataset):
    def __init__(self, base_img_path,base_mask_path, size,mode):
        img_name = os.listdir(base_img_path)
        mask_name = os.listdir(base_mask_path)

        imgs,masks = [],[]
        for idx in range(len(img_name)):
            img_path = os.path.join(base_img_path,img_name[idx])
            mask_path = os.path.join(base_mask_path,mask_name[idx])
            image = sitk.GetArrayFromImage(sitk.ReadImage(img_path))  
            mask = sitk.GetArrayFromImage(sitk.ReadImage(mask_path))  
            imgs.append(image)
            masks.append(mask)

        self.train_imgs = imgs[:3600]
        self.train_masks = masks[:3600]
        self.test_imgs = imgs[3600:]
        self.test_masks = masks[3600:]

        if mode == 'train':
            self.transform = transforms.Compose([
                JNUtranstoimg(),
                Resize((size, size)),
                RandomHorizontalFlip(p=0.5),
                RandomVerticalFlip(p=0.5),
                ToTensor(),
                Normalize()
            ])
        else:
            self.transform = transforms.Compose([
                JNUtranstoimg(),
                Resize((size, size)),
                ToTensor(),
                Normalize()
            ])

    def __getitem__(self, idx):
        image = self.test_imgs[idx]
        label = self.test_masks[idx]

        data = {'image': image, 'label': label}
        data = self.transform(data)
        return data

    def __len__(self):
        return len(self.test_imgs)