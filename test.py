import argparse
import os
import torch
import numpy as np
from model2 import ImageSegmentation
from dataset import FullDataset
from torch.utils.data import DataLoader
from PIL import Image
import torch.nn as nn
import cv2

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", type=str, default='output/BUSI/SAM2-UNet-10.pth',
                help="path to the checkpoint of LGFFM")
parser.add_argument("--test_image_path", type=str,
                    default='data/BUSI/all/img.yaml',
                    
                    # default='data/thyroid/DDTI/img.yaml',
                    # default='data/Heart/HMC-QU/img.yaml',
                    # default='data/Abdomen/HC18/img.yaml',
                    help="path to the image files for testing")
parser.add_argument("--test_gt_path", type=str,
                    default='data/BUSI/all/ann.yaml',
                    # default='data/thyroid/DDTI/ann.yaml',
                    # default='data/Heart/HMC-QU/ann.yaml',
                    # default='data/Abdomen/HC18/ann.yaml',
                    help="path to the mask files for testing")
parser.add_argument("--save_path", type=str, default='output/',
                    help="path to save the predicted masks")
args = parser.parse_args()


def reconstruct_from_patches(patches, original_size=(768, 768), patch_size=256, rows=3, cols=3):
    """
    将patch列表重新拼接为原始图像
    
    参数:
        patches: patch列表，每个patch为256×256
        original_size: 原始图像尺寸 (高度, 宽度)
        patch_size: patch尺寸
        rows: 行数
        cols: 列数
    
    返回:
        重构后的图像
    """
    if len(patches) != rows * cols:
        raise ValueError(f"需要 {rows*cols} 个patches，但提供了 {len(patches)} 个")
    
    # 创建空白图像
    if len(patches[0].shape) == 3:  # 彩色图像
        reconstructed = np.zeros((original_size[0], original_size[1], patches[0].shape[2]), dtype=patches[0].dtype)
    else:  # 灰度图像
        reconstructed = np.zeros(original_size, dtype=patches[0].dtype)
    
    # 将patches放回原位
    patch_idx = 0
    for i in range(rows):
        for j in range(cols):
            y_start = i * patch_size
            y_end = y_start + patch_size
            x_start = j * patch_size
            x_end = x_start + patch_size
            
            # 确保索引不超出边界
            y_end = min(y_end, original_size[0])
            x_end = min(x_end, original_size[1])
            
            # 提取patch的有效部分
            patch_h = y_end - y_start
            patch_w = x_end - x_start
            
            patch = patches[patch_idx]
            
            # 如果patch大小不匹配，调整patch大小
            if patch.shape[0] != patch_h or patch.shape[1] != patch_w:
                if len(patch.shape) == 3:
                    patch = cv2.resize(patch, (patch_w, patch_h))
                else:
                    patch = cv2.resize(patch, (patch_w, patch_h), interpolation=cv2.INTER_NEAREST)
            
            reconstructed[y_start:y_end, x_start:x_end] = patch
            patch_idx += 1
    
    return reconstructed

def predict_step(logits):
    pixel_prob = F.softmax(logits, dim=1)
    pixel_pred = torch.argmax(pixel_prob, dim=1)
    return pixel_pred

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = FullDataset(args.test_image_path, args.test_gt_path, 256, mode='test')

    test_loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=8)

    model = ImageSegmentation()
    model.load_state_dict(torch.load(args.checkpoint), strict=True)
    model.eval()
    model = model.to(device)
    os.makedirs(args.save_path, exist_ok=True)

    patches = []
    for i, (image_name,batch) in enumerate(test_loader):
        with torch.no_grad():
            image = batch['image']
            image = image.to(device)
            target = batch['label']
            target = target.to(device)
            res,_ = model(image,target)
            res = res.sigmoid().data.cpu()
            res = res.numpy().squeeze(0).squeeze(0)
            binary_pred = (res > 0.5).astype(np.int64)
            res = (binary_pred * 255).astype(np.uint8)

            # patches.append(res)
            # if((i + 1) % 9 == 0):
            #     reconstructed = reconstruct_from_patches(patches)
            #     output_path = os.path.join(args.save_path,f'{image_name[0]}.png')
            #     cv2.imwrite(output_path, reconstructed)
            #     patches = []
            base = image_name[0]
            if not base.lower().endswith('.png'):
                base = base + '.png'
            stem, ext = os.path.splitext(base)
            name = f"{stem}_{i:05d}{ext}"
            output_path = os.path.join(args.save_path, name)
            cv2.imwrite(output_path, res)
            
            #Image.fromarray(res).save(os.path.join(args.save_path, f'{i+1}.png'))


    print("Done")


if __name__ == '__main__':
    main()


"""
# test Carotid_Artery_Ultrasound_Images
python test.py --checkpoint './Image-segmentation/output/Ultrasound/checkpoint/Seg-70.pth' \
--test_image_path './Image-segmentation/data/Ultrasound/test/img.yaml' \
--test_gt_path './Image-segmentation/data/Ultrasound/test/ann.yaml'   \
--save_path './Image-segmentation/output/Ultrasound/test_output'

# test DDTI
python test.py --checkpoint './Image-segmentation/output/DDTI/checkpoint/Seg-70.pth' \
--test_image_path './Image-segmentation/data/DDTI/test/img.yaml' \
--test_gt_path './Image-segmentation/data/DDTI/test/ann.yaml'   \
--save_path './Image-segmentation/output/DDTI/test_output'

# test HC-18
python test.py --checkpoint './Image-segmentation/output/HC-18/checkpoint/Seg-70.pth' \
--test_image_path './Image-segmentation/data/HC-18/test/img.yaml' \
--test_gt_path './Image-segmentation/data/HC-18/test/ann.yaml'   \
--save_path './Image-segmentation/output/HC-18/test_output'

# test TN3K
python test.py --checkpoint './Image-segmentation/output/TN3K/checkpoint/Seg-140.pth' \
--test_image_path './Image-segmentation/data/TN3K/test/img.yaml' \
--test_gt_path './Image-segmentation/data/TN3K/test/ann.yaml'   \
--save_path './Image-segmentation/output/TN3K/test_output'

# test FICS-PCB
python test.py --checkpoint './Image-segmentation/output/FICS-PCB/checkpoint/Seg-70.pth' \
--test_image_path './Image-segmentation/data/FICS-PCB/test/img.yaml' \
--test_gt_path './Image-segmentation/data/FICS-PCB/test/ann.yaml'   \
--save_path './Image-segmentation/output/FICS-PCB/test_output'

# test FICS-PCB + noise
python test.py --checkpoint './Image-segmentation/output/FICS-PCB/checkpoint/Seg-70.pth' \
--test_image_path './Image-segmentation/data/FICS-PCB/Addnoise/img.yaml' \
--test_gt_path './Image-segmentation/data/FICS-PCB/Addnoise/ann.yaml'   \
--save_path './Image-segmentation/output/FICS-PCB/test_noiseoutput'

# test FPIC
python test.py --checkpoint './Image-segmentation/output/FPIC/checkpoint/Seg-100.pth' \
--test_image_path './Image-segmentation/data/FPIC/train/img.yaml' \
--test_gt_path './Image-segmentation/data/FPIC/train/ann.yaml'   \
--save_path './Image-segmentation/output/FPIC/test_output'
"""

