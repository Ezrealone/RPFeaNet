"""
UNet test script. Run from project root: python traintest/test_unet.py ...
"""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import argparse
import torch
import torch.nn.functional as F
import numpy as np
import cv2
import PIL
from model_unet import UNet
from dataset import FullDataset, CAMUSDataset, JNUIFMDataset
from torch.utils.data import DataLoader

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
parser = argparse.ArgumentParser("UNet Test")
parser.add_argument("--checkpoint", type=str, default='output/BUSI_unet/UNet-20.pth',
                    help="path to the UNet checkpoint .pth")
parser.add_argument("--test_image_path", type=str, default='data/BUSI/all/img.yaml',
                    help="path to the image files for testing")
parser.add_argument("--test_gt_path", type=str, default='data/BUSI/all/ann.yaml',
                    help="path to the mask files for testing")
parser.add_argument("--save_path", type=str, default='output/',
                    help="path to save the predicted masks")
args = parser.parse_args()

def tensor_to_image(tensor):
    """
    将模型输入的张量图片转换为可保存的 numpy 数组（处理归一化和维度）
    """
    # 从 GPU 移到 CPU，去除 batch 维度，转换为 numpy
    img = tensor.data.cpu().numpy().squeeze(0)
    # 如果是 CHW 格式（通道在前），转换为 HWC 格式（通道在后）
    if img.ndim == 3 and img.shape[0] in [1, 3]:
        img = np.transpose(img, (1, 2, 0))
    # 还原归一化（假设输入图片被归一化到 [0,1] 或 [-1,1]，这里处理常见的 [0,1] 情况）
    img = (img*255).astype(np.uint8)
    # 如果是单通道，转换为灰度图格式
    if img.ndim == 3 and img.shape[-1] == 1:
        img = img.squeeze(-1)
    return img


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = FullDataset(args.test_image_path, args.test_gt_path, 256, mode='test')

    # dataset  = CAMUSDataset('/data/Student-24/MaXiao/Image-segmentation/dataset/CAMUS/image_dataset.hdf5',256,mode='test')
    # dataset = JNUIFMDataset('/data/Student-24/MaXiao/Image-segmentation/dataset/JNU-IFM/image_mha','/data/Student-24/MaXiao/Image-segmentation/dataset/JNU-IFM/label_mha',256, mode='test')




    test_loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=8)

    model = UNet(in_channels=3, out_channels=1)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device), strict=True)
    model.eval()
    model = model.to(device)
    os.makedirs(args.save_path, exist_ok=True)

    for i, (image_name, batch) in enumerate(test_loader):
        with torch.no_grad():
            # print(type(batch))
            image = batch['image'].to(device)
            target = batch['label'].to(device)
            res, _ = model(image, target)
            res = res.sigmoid().data.cpu()
            # print(res.shape)
            res = res.numpy().squeeze(0).squeeze(0)
            binary_pred = (res > 0.5).astype(np.int64)
            res_img = (binary_pred * 255).astype(np.uint8)

                    # 处理原始图片（image）
            # img_original = tensor_to_image(image)
            
            # 处理原始标签（gt/target）
            gt_original = tensor_to_image(target)
        base = image_name[0]
        if not base.lower().endswith('.png'):
            base = base + '.png'
        stem, ext = os.path.splitext(base)

        # name = f"{stem}_{i:05d}{ext}"
        # output_path = os.path.join(args.save_path, name)
        # cv2.imwrite(output_path, res)

         # 构建三类图片的文件名：img_xxx.png、gt_xxx.png、res_xxx.png
        # img_name = f"{stem}_img_{i:05d}{ext}"
        gt_name = f"{stem}_gt_{i:05d}{ext}"
        res_name = f"{stem}_res_{i:05d}{ext}"
        
        # 构建保存路径
        # img_path = os.path.join(args.save_path, img_name)
        gt_path = os.path.join(args.save_path, gt_name)
        res_path = os.path.join(args.save_path, res_name)
        
        # 确保保存目录存在
        os.makedirs(args.save_path, exist_ok=True)
        
        # 保存图片
        # cv2.imwrite(img_path, img_original)
        cv2.imwrite(gt_path, gt_original)
        cv2.imwrite(res_path, res_img)
        
        # 可选：打印保存信息，方便调试   原图: {img_path}\n
        print(f"已保存：\n    标签: {gt_path}\n  预测: {res_path}")

    print("Done")


def main_cmaus():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # dataset = FullDataset(args.test_image_path, args.test_gt_path, 256, mode='test')

    dataset  = CAMUSDataset('/data/Student-24/MaXiao/Image-segmentation/dataset/CAMUS/image_dataset.hdf5',256,mode='test')
    # dataset = JNUIFMDataset('/data/Student-24/MaXiao/Image-segmentation/dataset/JNU-IFM/image_mha','/data/Student-24/MaXiao/Image-segmentation/dataset/JNU-IFM/label_mha',256, mode='test')




    test_loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=8)

    model = UNet(in_channels=3, out_channels=4)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device), strict=True)
    model.eval()
    model = model.to(device)
    os.makedirs(args.save_path, exist_ok=True)

    for i, (image_name, batch) in enumerate(test_loader):
        with torch.no_grad():
            # print(type(batch))
            image = batch['image'].to(device)
            target = batch['label'].to(device)
            res, _ = model(image, target)
            res = res.sigmoid().data.cpu()
            print(res.shape)

            pred_mask = torch.argmax(res, dim=1)
            pred_mask = pred_mask.squeeze(0).cpu().numpy().astype(np.uint8)
            # 3. （可选）使用调色板给不同类别上色（如果需要可视化彩色结果）
        palette =  [
        (0, 0, 0),       # 类别0：黑色（背景）
        (255, 0, 0),     # 类别1：红色
        (0, 255, 0),     # 类别2：绿色
        (0, 0, 255)      # 类别3：蓝色
    ]
        if palette is not None:
            # 创建调色板映射
            color_mask = np.zeros((pred_mask.shape[0], pred_mask.shape[1], 3), dtype=np.uint8)
            for class_idx, color in enumerate(palette):
                color_mask[pred_mask == class_idx] = color
            # 转换为PIL图片
            img = PIL.Image.fromarray(color_mask)
        else:
            # 灰度图（直接保存类别索引值）
            img = PIL.Image.fromarray(pred_mask)
        

        base = image_name[0]
        if not base.lower().endswith('.png'):
            base = base + '.png'
        stem, ext = os.path.splitext(base)
        name = f"{stem}_{i:05d}{ext}"
        output_path = os.path.join(args.save_path, name)

        # 4. 确保保存目录存在
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # 5. 保存为PNG图片
        img.save(output_path)
        print(f"分割结果已保存至: {output_path}")

        # res = res.numpy().squeeze(0).squeeze(0)
        # binary_pred = (res > 0.5).astype(np.int64)
        # res = (binary_pred * 255).astype(np.uint8)





        # cv2.imwrite(output_path, res)

    print("Done")



if __name__ == '__main__':
    main()
    # main_cmaus()





"""
# Run from project root: cd /data/Student-24/MaXiao/Image-segmentation
# 每个测试样本保存一张 256x256 预测图

# test Ultrasound (UNet)  v
python traintest/test_unet.py \
--checkpoint '/data/Student-24/MaXiao/Image-segmentation/output/Ultrasound_unet/checkpoint/UNet-300.pth' \
--test_image_path '/data/Student-24/MaXiao/Image-segmentation/data/Ultrasound/test/img.yaml' \
--test_gt_path '/data/Student-24/MaXiao/Image-segmentation/data/Ultrasound/test/ann.yaml' \
--save_path '/data/Student-24/MaXiao/Image-segmentation/output/Ultrasound_unet/test_output'

# test CAMUS (UNet)   v
python traintest/test_unet.py --checkpoint '/data/Student-24/MaXiao/Image-segmentation/output/CAMUS_unet/checkpoint/UNet-300.pth' \
--test_image_path '/data/Student-24/MaXiao/Image-segmentation/data/CAMUS/test/img.yaml' \
--test_gt_path '/data/Student-24/MaXiao/Image-segmentation/data/CAMUS/test/ann.yaml' \
--save_path '/data/Student-24/MaXiao/Image-segmentation/output/CAMUS_unet/test_output'

# test DDTI (UNet)    v
python traintest/test_unet.py --checkpoint '/data/Student-24/MaXiao/Image-segmentation/output/DDTI_unet/checkpoint/UNet-300.pth' \
--test_image_path '/data/Student-24/MaXiao/Image-segmentation/data/DDTI/test/img.yaml' \
--test_gt_path '/data/Student-24/MaXiao/Image-segmentation/data/DDTI/test/ann.yaml' \
--save_path '/data/Student-24/MaXiao/Image-segmentation/output/DDTI_unet/test_output'

# test HC-18 (UNet)   v
python traintest/test_unet.py --checkpoint '/data/Student-24/MaXiao/Image-segmentation/output/HC-18_unet/checkpoint/UNet-300.pth' \
--test_image_path '/data/Student-24/MaXiao/Image-segmentation/data/HC-18/test/img.yaml' \
--test_gt_path '/data/Student-24/MaXiao/Image-segmentation/data/HC-18/test/ann.yaml' \
--save_path '/data/Student-24/MaXiao/Image-segmentation/output/HC-18_unet/test_output'

# test JNU-IFM (UNet)
python traintest/test_unet.py --checkpoint '/data/Student-24/MaXiao/Image-segmentation/output/JNU-IFM_unet/checkpoint/UNet-70.pth' \
--test_image_path '/data/Student-24/MaXiao/Image-segmentation/data/JNU-IFM/test/img.yaml' \
--test_gt_path '/data/Student-24/MaXiao/Image-segmentation/data/JNU-IFM/test/ann.yaml' \
--save_path '/data/Student-24/MaXiao/Image-segmentation/output/JNU-IFM_unet/test_output'

# test TN3K (UNet)
python traintest/test_unet.py --checkpoint '/data/Student-24/MaXiao/Image-segmentation/output/TN3K_unet/checkpoint/UNet-140.pth' \
--test_image_path '/data/Student-24/MaXiao/Image-segmentation/data/TN3K/test/img.yaml' \
--test_gt_path '/data/Student-24/MaXiao/Image-segmentation/data/TN3K/test/ann.yaml' \
--save_path '/data/Student-24/MaXiao/Image-segmentation/output/TN3K_unet/test_output'

# test FICS-PCB (UNet)
python traintest/test_unet.py --checkpoint '/data/Student-24/MaXiao/Image-segmentation/output/FICS-PCB_unet/checkpoint/UNet-70.pth' \
--test_image_path '/data/Student-24/MaXiao/Image-segmentation/data/FICS-PCB/test/img.yaml' \
--test_gt_path '/data/Student-24/MaXiao/Image-segmentation/data/FICS-PCB/test/ann.yaml' \
--save_path '/data/Student-24/MaXiao/Image-segmentation/output/FICS-PCB_unet/test_output'

# test FICS-PCB + noise (UNet)
python traintest/test_unet.py --checkpoint '/data/Student-24/MaXiao/Image-segmentation/output/FICS-PCB_unet/checkpoint/UNet-70.pth' \
--test_image_path '/data/Student-24/MaXiao/Image-segmentation/data/FICS-PCB/Addnoise/img.yaml' \
--test_gt_path '/data/Student-24/MaXiao/Image-segmentation/data/FICS-PCB/Addnoise/ann.yaml' \
--save_path '/data/Student-24/MaXiao/Image-segmentation/output/FICS-PCB_unet/test_noiseoutput'

# test FPIC (UNet)
python traintest/test_unet.py --checkpoint '/data/Student-24/MaXiao/Image-segmentation/output/FPIC_unet/checkpoint/UNet-100.pth' \
--test_image_path '/data/Student-24/MaXiao/Image-segmentation/data/FPIC/train/img.yaml' \
--test_gt_path '/data/Student-24/MaXiao/Image-segmentation/data/FPIC/train/ann.yaml' \
--save_path '/data/Student-24/MaXiao/Image-segmentation/output/FPIC_unet/test_output'
"""
