import os
import argparse
import torch
import torch.nn as nn
import torch.optim as opt
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
from dataset import FullDataset,CAMUSDataset,JNUIFMDataset
from model2 import ImageSegmentation
import warnings
warnings.filterwarnings('ignore', category=UserWarning, message='pkg_resources is deprecated')



os.environ["CUDA_VISIBLE_DEVICES"] = "0"
parser = argparse.ArgumentParser("SAM2-UNet")
parser.add_argument("--train_image_path", type=str, default='data/BUSI/all/img.yaml',
                    help="path to the image that used to train the model")
parser.add_argument("--train_mask_path", type=str, default='data/BUSI/all/ann.yaml',
                    help="path to the mask file for training")
parser.add_argument('--save_path', type=str, default='output/BUSI',
                    help="path to store the checkpoint")
parser.add_argument("--epoch", type=int, default=300,
                    help="training epochs")
parser.add_argument("--lr", type=float, default=0.0001, help="learning rate")
parser.add_argument("--batch_size", default=12, type=int)
parser.add_argument("--weight_decay", default=5e-4, type=float)
parser.add_argument("--retrain", type=str, default=True,
                    help="resume training from checkpoint instead of learning from scratch")
parser.add_argument("--resume", type=str, default=True,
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
    #print("wbce: ",wbce,"wiou: ",wiou)
    return (wbce + wiou).mean()


def main(args):    
    dataset = FullDataset(args.train_image_path, args.train_mask_path, 256, mode='train')
    #dataset  = CAMUSDataset('./Image-segmentation/dataset/CAMUS/image_dataset.hdf5',256,mode='train')
    #dataset = JNUIFMDataset('./Image-segmentation/dataset/JNU-IFM/image_mha','./Image-segmentation/dataset/JNU-IFM/label_mha',256, mode='train')
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=8, pin_memory=True, drop_last=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = ImageSegmentation()
    # if args.retrain and args.resume:
    #     model.load_state_dict(torch.load(args.resume, map_location=device), strict=True)
    #     print('[Resume] Loaded checkpoint from', args.resume)


    model.to(device)
    optim = opt.AdamW([{"params":model.parameters(), "initial_lr": args.lr}], lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optim, args.epoch, eta_min=1.0e-7)
    os.makedirs(args.save_path, exist_ok=True)
    criterion = nn.CrossEntropyLoss()
    model.train()
    for epoch in range(args.epoch):
        for i, (_,batch) in enumerate(dataloader):
            x = batch['image']
            target = batch['label'] #* 255
            x = x.to(device)
            target = target.to(device)
            optim.zero_grad()
            pred,loss_sppg = model(x, target)
            
            #target = target.squeeze(dim = 1).long()
            #loss = criterion(pred,target) + loss_sppg

            loss = structure_loss(pred, target) + loss_sppg
            loss.backward()
            optim.step()
            if (i + 1) % 10 == 0:
                print("epoch:{}-{}: loss:{}".format(epoch + 1, i + 1, loss.item()))
            
        
        scheduler.step()
        if (epoch+1) % 20 == 0 or (epoch+1) == args.epoch:
            state_dict = model.state_dict()
            torch.save(state_dict, os.path.join(args.save_path, 'Seg-%d.pth' % (epoch + 1)))
            print('[Saving Snapshot:]', os.path.join(args.save_path, 'Seg-%d.pth'% (epoch + 1)))
        


if __name__ == "__main__":
    main(args)

"""
# train Ultrasound
python train_RPFeaNet.py --train_image_path './Image-segmentation/data/Ultrasound/train/img.yaml' \
--train_mask_path './Image-segmentation/data/Ultrasound/train/ann.yaml' \
--save_path './Image-segmentation/output/Ultrasound/checkpoint' 

# train CAMUS
python train_RPFeaNet.py --train_image_path './Image-segmentation/data/CAMUS/train/img.yaml' \
--train_mask_path './Image-segmentation/data/CAMUS/train/ann.yaml' \
--save_path './Image-segmentation/output/CAMUS/checkpoint' 

# train DDTI
python train_RPFeaNet.py --train_image_path './Image-segmentation/data/DDTI/train/img.yaml' \
--train_mask_path './Image-segmentation/data/DDTI/train/ann.yaml' \
--save_path './Image-segmentation/output/DDTI/checkpoint' 

# train HC-18
python train_RPFeaNet.py --train_image_path './Image-segmentation/data/HC-18/train/img.yaml' \
--train_mask_path './Image-segmentation/data/HC-18/train/ann.yaml' \
--save_path './Image-segmentation/output/HC-18/checkpoint' 

# train JNU-IFM
python train_RPFeaNet.py --train_image_path './Image-segmentation/data/JNU-IFM/train/img.yaml' \
--train_mask_path './Image-segmentation/data/JNU-IFM/train/ann.yaml' \
--save_path './Image-segmentation/output/JNU-IFM/checkpoint' 

# train TN3K
python train_RPFeaNet.py --train_image_path './Image-segmentation/data/TN3K/train/img.yaml' \
--train_mask_path './Image-segmentation/data/TN3K/train/ann.yaml' \
--save_path './Image-segmentation/output/TN3K/checkpoint' 

# retrain from checkpoint (e.g. resume from Seg-40.pth)
python train.py --retrain --resume './Image-segmentation/output/FPIC/checkpoint/Seg-40.pth' \
--train_image_path '...' --train_mask_path '...' --save_path '...'
"""