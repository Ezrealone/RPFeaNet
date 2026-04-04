"""
UNet training script. Run from project root: python traintest/train_unet.py ...
"""
import os
import sys

# add project root so dataset and model_unet can be imported
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import argparse
import torch
import torch.nn as nn
import torch.optim as opt
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
from dataset import FullDataset, CAMUSDataset, JNUIFMDataset
from model_unet import UNet
import warnings
warnings.filterwarnings('ignore', category=UserWarning, message='pkg_resources is deprecated')


os.environ["CUDA_VISIBLE_DEVICES"] = "2"
parser = argparse.ArgumentParser("UNet")
parser.add_argument("--train_image_path", type=str, default='data/BUSI/all/img.yaml',
                    help="path to the image that used to train the model")
parser.add_argument("--train_mask_path", type=str, default='data/BUSI/all/ann.yaml',
                    help="path to the mask file for training")
parser.add_argument('--save_path', type=str, default='output/BUSI_unet',
                    help="path to store the checkpoint")
parser.add_argument("--epoch", type=int, default=300,
                    help="training epochs")
parser.add_argument("--lr", type=float, default=0.0001, help="learning rate")
parser.add_argument("--batch_size", default=12, type=int)
parser.add_argument("--weight_decay", default=5e-4, type=float)
parser.add_argument("--retrain", action="store_true",
                    help="resume training from checkpoint instead of learning from scratch")
parser.add_argument("--resume", type=str, default=None,
                    help="path to checkpoint .pth file (required when --retrain)")
args = parser.parse_args()


def structure_loss(pred, mask):
    weit = 1 + 5*torch.abs(F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask)
    wbce = F.binary_cross_entropy_with_logits(pred, mask, reduce='none')
    wbce = (weit*wbce).sum(dim=(2, 3)) / weit.sum(dim=(2, 3))
    pred = torch.sigmoid(pred)
    inter = ((pred * mask)*weit).sum(dim=(2, 3))
    union = ((pred + mask)*weit).sum(dim=(2, 3))
    wiou = 1 - (inter + 1)/(union - inter+1)
    return (wbce + wiou).mean()


def main(args):
    # dataset = FullDataset(args.train_image_path, args.train_mask_path, 256, mode='train')
    # dataset  = CAMUSDataset('/data/Student-24/MaXiao/Image-segmentation/dataset/CAMUS/image_dataset.hdf5',256,mode='train')
    dataset = JNUIFMDataset('/data/Student-24/MaXiao/Image-segmentation/dataset/JNU-IFM/image_mha','/data/Student-24/MaXiao/Image-segmentation/dataset/JNU-IFM/label_mha',256, mode='train')
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=8, pin_memory=True, drop_last=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = UNet(in_channels=3, out_channels=3)
    if args.retrain and args.resume:
        model.load_state_dict(torch.load(args.resume, map_location=device), strict=True)
        print('[Resume] Loaded checkpoint from', args.resume)
    elif args.retrain and not args.resume:
        raise ValueError('--retrain is set but --resume checkpoint path is not provided')
    model.to(device)
    optim = opt.AdamW([{"params": model.parameters(), "initial_lr": args.lr}], lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optim, args.epoch, eta_min=1.0e-7)
    os.makedirs(args.save_path, exist_ok=True)
    model.train()
    for epoch in range(args.epoch):
        for i, (image) in enumerate(dataloader):

            # print(image['image'])
            
            x = image['image']
            target = image['label']


        # for i, (image_name, image) in enumerate(dataloader):

        #     # print(image['image'])
            
        #     x = image['image']
        #     target = image['label']

            # print(x.shape,target.shape)

        # for i, (_, batch) in enumerate(dataloader):
            
        #     x = batch['image']
        #     target = batch['label']
            x = x.to(device)
            target = target.to(device)
            optim.zero_grad()
            pred, loss_sppg = model(x, target)
            loss = structure_loss(pred, target) + loss_sppg
            loss.backward()
            optim.step()
            if (i + 1) % 10 == 0:
                print("epoch:{}-{}: loss:{}".format(epoch + 1, i + 1, loss.item()))

        scheduler.step()
        if (epoch + 1) % 20 == 0 or (epoch + 1) == args.epoch:
            state_dict = model.state_dict()
            ckpt_name = 'UNet-%d.pth' % (epoch + 1)
            torch.save(state_dict, os.path.join(args.save_path, ckpt_name))
            print('[Saving Snapshot:]', os.path.join(args.save_path, ckpt_name))


if __name__ == "__main__":
    main(args)

"""
# Run from project root: cd /data/Student-24/MaXiao/Image-segmentation

# train Ultrasound (UNet)
python traintest/train_unet.py --train_image_path '/data/Student-24/MaXiao/Image-segmentation/data/Ultrasound/train/img.yaml' \
--train_mask_path '/data/Student-24/MaXiao/Image-segmentation/data/Ultrasound/train/ann.yaml' \
--save_path '/data/Student-24/MaXiao/Image-segmentation/output/Ultrasound_unet/checkpoint'

# train CAMUS (UNet)   v
python traintest/train_unet.py --train_image_path '/data/Student-24/MaXiao/Image-segmentation/data/CAMUS/train/img.yaml' \
--train_mask_path '/data/Student-24/MaXiao/Image-segmentation/data/CAMUS/train/ann.yaml' \
--save_path '/data/Student-24/MaXiao/Image-segmentation/output/CAMUS_unet/checkpoint'

# train DDTI (UNet)  v
python traintest/train_unet.py --train_image_path '/data/Student-24/MaXiao/Image-segmentation/data/DDTI/train/img.yaml' \
--train_mask_path '/data/Student-24/MaXiao/Image-segmentation/data/DDTI/train/ann.yaml' \
--save_path '/data/Student-24/MaXiao/Image-segmentation/output/DDTI_unet/checkpoint'

# train HC-18 (UNet)  
python traintest/train_unet.py --train_image_path '/data/Student-24/MaXiao/Image-segmentation/data/HC-18/train/img.yaml' \
--train_mask_path '/data/Student-24/MaXiao/Image-segmentation/data/HC-18/train/ann.yaml' \
--save_path '/data/Student-24/MaXiao/Image-segmentation/output/HC-18_unet/checkpoint'

# train JNU-IFM (UNet)
python traintest/train_unet.py --train_image_path '/data/Student-24/MaXiao/Image-segmentation/data/JNU-IFM/train/img.yaml' \
--train_mask_path '/data/Student-24/MaXiao/Image-segmentation/data/JNU-IFM/train/ann.yaml' \
--save_path '/data/Student-24/MaXiao/Image-segmentation/output/JNU-IFM_unet/checkpoint'

# train TN3K (UNet)
python traintest/train_unet.py --train_image_path '/data/Student-24/MaXiao/Image-segmentation/data/TN3K/train/img.yaml' \
--train_mask_path '/data/Student-24/MaXiao/Image-segmentation/data/TN3K/train/ann.yaml' \
--save_path '/data/Student-24/MaXiao/Image-segmentation/output/TN3K_unet/checkpoint'

# train FICS-PCB (UNet)
python traintest/train_unet.py --train_image_path '/data/Student-24/MaXiao/Image-segmentation/data/FICS-PCB/train/img.yaml' \
--train_mask_path '/data/Student-24/MaXiao/Image-segmentation/data/FICS-PCB/train/ann.yaml' \
--save_path '/data/Student-24/MaXiao/Image-segmentation/output/FICS-PCB_unet/checkpoint'

# train FPIC (UNet)
python traintest/train_unet.py --train_image_path '/data/Student-24/MaXiao/Image-segmentation/data/FPIC/train/img.yaml' \
--train_mask_path '/data/Student-24/MaXiao/Image-segmentation/data/FPIC/train/ann.yaml' \
--save_path '/data/Student-24/MaXiao/Image-segmentation/output/FPIC_unet/checkpoint'

# retrain from checkpoint (e.g. resume from UNet-40.pth)
python traintest/train_unet.py --retrain --resume '/data/Student-24/MaXiao/Image-segmentation/output/FPIC_unet/checkpoint/UNet-40.pth' \
--train_image_path '/data/Student-24/MaXiao/Image-segmentation/data/FPIC/train/img.yaml' \
--train_mask_path '/data/Student-24/MaXiao/Image-segmentation/data/FPIC/train/ann.yaml' \
--save_path '/data/Student-24/MaXiao/Image-segmentation/output/FPIC_unet/checkpoint'
"""
