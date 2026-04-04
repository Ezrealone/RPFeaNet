"""
Attention UNet test script. Run from project root: python traintest/test_attunet.py ...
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
from model.model_attunet import AttentionUNet
from dataset import FullDataset, CAMUSDataset, JNUIFMDataset
from torch.utils.data import DataLoader

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
parser = argparse.ArgumentParser("Attention UNet Test")
parser.add_argument(
    "--checkpoint",
    type=str,
    default="output/BUSI_attunet/AttUNet-20.pth",
    help="path to the Attention UNet checkpoint .pth",
)
parser.add_argument(
    "--test_image_path",
    type=str,
    default="data/BUSI/all/img.yaml",
    help="path to the image files for testing",
)
parser.add_argument(
    "--test_gt_path",
    type=str,
    default="data/BUSI/all/ann.yaml",
    help="path to the mask files for testing",
)
parser.add_argument(
    "--save_path",
    type=str,
    default="output/",
    help="path to save the predicted masks",
)
args = parser.parse_args()


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = FullDataset(args.test_image_path, args.test_gt_path, 256, mode='test')

    # dataset = CAMUSDataset(
    #     "/data/Student-24/MaXiao/Image-segmentation/dataset/CAMUS/image_dataset.hdf5",
    #     256,
    #     mode="test",
    # )
    # dataset = JNUIFMDataset('/data/Student-24/MaXiao/Image-segmentation/dataset/JNU-IFM/image_mha','/data/Student-24/MaXiao/Image-segmentation/dataset/JNU-IFM/label_mha',256, mode='test')

    test_loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=8)

    model = AttentionUNet(img_ch=3, output_ch=1)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device), strict=True)
    model.eval()
    model = model.to(device)
    os.makedirs(args.save_path, exist_ok=True)

    for i, (image_name, batch) in enumerate(test_loader):
        with torch.no_grad():
            image = batch["image"].to(device)
            # target = batch['label'].to(device)
            logits = model(image)
            res = torch.sigmoid(logits).data.cpu()
            res = res.numpy().squeeze(0).squeeze(0)
            binary_pred = (res > 0.5).astype(np.int64)
            res = (binary_pred * 255).astype(np.uint8)
        base = image_name[0]
        if not base.lower().endswith(".png"):
            base = base + ".png"
        stem, ext = os.path.splitext(base)
        name = f"{stem}_{i:05d}{ext}"
        output_path = os.path.join(args.save_path, name)
        cv2.imwrite(output_path, res)

    print("Done")


if __name__ == "__main__":
    main()

"""
Run from project root: cd /data/Student-24/MaXiao/Image-segmentation
# 每个测试样本保存一张 256x256 预测图

# test Ultrasound (Attention UNet)
python traintest/test_attunet.py \
--checkpoint '/data/Student-24/MaXiao/Image-segmentation/output/Ultrasound_attunet/checkpoint/AttUNet-300.pth' \
--test_image_path '/data/Student-24/MaXiao/Image-segmentation/data/Ultrasound/test/img.yaml' \
--test_gt_path '/data/Student-24/MaXiao/Image-segmentation/data/Ultrasound/test/ann.yaml' \
--save_path '/data/Student-24/MaXiao/Image-segmentation/output/Ultrasound_attunet/test_output'

# test CAMUS (Attention UNet)
python traintest/test_attunet.py --checkpoint '/data/Student-24/MaXiao/Image-segmentation/output/CAMUS_attunet/checkpoint/AttUNet-300.pth' \
--test_image_path '/data/Student-24/MaXiao/Image-segmentation/data/CAMUS/test/img.yaml' \
--test_gt_path '/data/Student-24/MaXiao/Image-segmentation/data/CAMUS/test/ann.yaml' \
--save_path '/data/Student-24/MaXiao/Image-segmentation/output/CAMUS_attunet/test_output'

# test DDTI (Attention UNet)
python traintest/test_attunet.py --checkpoint '/data/Student-24/MaXiao/Image-segmentation/output/DDTI_attunet/checkpoint/AttUNet-300.pth' \
--test_image_path '/data/Student-24/MaXiao/Image-segmentation/data/DDTI/test/img.yaml' \
--test_gt_path '/data/Student-24/MaXiao/Image-segmentation/data/DDTI/test/ann.yaml' \
--save_path '/data/Student-24/MaXiao/Image-segmentation/output/DDTI_attunet/test_output'

# test HC-18 (Attention UNet)
python traintest/test_attunet.py --checkpoint '/data/Student-24/MaXiao/Image-segmentation/output/HC-18_attunet/checkpoint/AttUNet-70.pth' \
--test_image_path '/data/Student-24/MaXiao/Image-segmentation/data/HC-18/test/img.yaml' \
--test_gt_path '/data/Student-24/MaXiao/Image-segmentation/data/HC-18/test/ann.yaml' \
--save_path '/data/Student-24/MaXiao/Image-segmentation/output/HC-18_attunet/test_output'

# test JNU-IFM (Attention UNet)
python traintest/test_attunet.py --checkpoint '/data/Student-24/MaXiao/Image-segmentation/output/JNU-IFM_attunet/checkpoint/AttUNet-70.pth' \
--test_image_path '/data/Student-24/MaXiao/Image-segmentation/data/JNU-IFM/test/img.yaml' \
--test_gt_path '/data/Student-24/MaXiao/Image-segmentation/data/JNU-IFM/test/ann.yaml' \
--save_path '/data/Student-24/MaXiao/Image-segmentation/output/JNU-IFM_attunet/test_output'

# test TN3K (Attention UNet)
python traintest/test_attunet.py --checkpoint '/data/Student-24/MaXiao/Image-segmentation/output/TN3K_attunet/checkpoint/AttUNet-140.pth' \
--test_image_path '/data/Student-24/MaXiao/Image-segmentation/data/TN3K/test/img.yaml' \
--test_gt_path '/data/Student-24/MaXiao/Image-segmentation/data/TN3K/test/ann.yaml' \
--save_path '/data/Student-24/MaXiao/Image-segmentation/output/TN3K_attunet/test_output'

# test FICS-PCB (Attention UNet)
python traintest/test_attunet.py --checkpoint '/data/Student-24/MaXiao/Image-segmentation/output/FICS-PCB_attunet/checkpoint/AttUNet-70.pth' \
--test_image_path '/data/Student-24/MaXiao/Image-segmentation/data/FICS-PCB/test/img.yaml' \
--test_gt_path '/data/Student-24/MaXiao/Image-segmentation/data/FICS-PCB/test/ann.yaml' \
--save_path '/data/Student-24/MaXiao/Image-segmentation/output/FICS-PCB_attunet/test_output'

# test FICS-PCB + noise (Attention UNet)
python traintest/test_attunet.py --checkpoint '/data/Student-24/MaXiao/Image-segmentation/output/FICS-PCB_attunet/checkpoint/AttUNet-70.pth' \
--test_image_path '/data/Student-24/MaXiao/Image-segmentation/data/FICS-PCB/Addnoise/img.yaml' \
--test_gt_path '/data/Student-24/MaXiao/Image-segmentation/data/FICS-PCB/Addnoise/ann.yaml' \
--save_path '/data/Student-24/MaXiao/Image-segmentation/output/FICS-PCB_attunet/test_noiseoutput'

# test FPIC (Attention UNet)
python traintest/test_attunet.py --checkpoint '/data/Student-24/MaXiao/Image-segmentation/output/FPIC_attunet/checkpoint/AttUNet-100.pth' \
--test_image_path '/data/Student-24/MaXiao/Image-segmentation/data/FPIC/train/img.yaml' \
--test_gt_path '/data/Student-24/MaXiao/Image-segmentation/data/FPIC/train/ann.yaml' \
--save_path '/data/Student-24/MaXiao/Image-segmentation/output/FPIC_attunet/test_output'
"""

