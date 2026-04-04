import numpy as np
from scipy.ndimage import distance_transform_edt
from skimage import metrics
from sklearn.metrics import f1_score
import torch
import torchvision.transforms.functional as F
from torchvision.transforms import InterpolationMode
from PIL import Image
import yaml

from model2 import ImageSegmentation
from model_unet import UNet
from dataset import FullDataset, CAMUSDataset, JNUIFMDataset
from torch.utils.data import DataLoader


def preprocess_mask(pred: np.ndarray, gt: np.ndarray) -> tuple:
    """
    图像分割掩码预处理：统一格式、二值化、展平，适配医学图像输入
    :param pred: 预测掩码 (H, W) / (C, H, W)，支持数组/张量
    :param gt: 真实掩码 (H, W) / (C, H, W)，支持数组/张量
    :return: 预处理后的二值化预测掩码、真实掩码 (flatten)
    """
    if isinstance(pred, torch.Tensor):
        pred = pred.detach().cpu().numpy()
    if isinstance(gt, torch.Tensor):
        gt = gt.detach().cpu().numpy()

    if pred.ndim == 3:
        pred = np.argmax(pred, axis=0)
    if gt.ndim == 3:
        gt = np.argmax(gt, axis=0)

    pred = (pred > 0).astype(np.uint8)
    gt = (gt > 0).astype(np.uint8)

    return pred.flatten(), gt.flatten()


def compute_jaccard(pred: np.ndarray, gt: np.ndarray) -> float:
    """计算Jaccard系数（IoU）：IoU = TP/(TP+FP+FN)"""
    pred_flat, gt_flat = preprocess_mask(pred, gt)
    intersection = np.sum(pred_flat & gt_flat)
    union = np.sum(pred_flat | gt_flat)
    return intersection / union if union != 0 else 1.0


def compute_dice(pred: np.ndarray, gt: np.ndarray) -> float:
    """计算Dice系数：Dice = 2TP/(2TP+FP+FN)"""
    pred_flat, gt_flat = preprocess_mask(pred, gt)
    intersection = np.sum(pred_flat & gt_flat)
    return (2. * intersection) / (np.sum(pred_flat) + np.sum(gt_flat)) if (np.sum(pred_flat) + np.sum(gt_flat)) != 0 else 1.0


def compute_assd(pred: np.ndarray, gt: np.ndarray) -> float:
    """计算平均对称表面距离ASSD（医学分割核心距离指标）"""
    pred_flat, gt_flat = preprocess_mask(pred, gt)
    pred = pred_flat.reshape(pred.shape)
    gt = gt_flat.reshape(gt.shape)

    if np.sum(pred) == 0 or np.sum(gt) == 0:
        return 0.0

    dist_pred = distance_transform_edt(1 - pred)
    dist_gt = distance_transform_edt(1 - gt)

    pred_boundary = dist_pred[gt == 1]
    gt_boundary = dist_gt[pred == 1]

    assd = (np.mean(pred_boundary) + np.mean(gt_boundary)) / 2.0
    return assd


def compute_mae(pred: np.ndarray, gt: np.ndarray) -> float:
    """计算平均绝对误差MAE：像素级误差均值"""
    pred_flat, gt_flat = preprocess_mask(pred, gt)
    return np.mean(np.abs(pred_flat.astype(np.float32) - gt_flat.astype(np.float32)))


def compute_weighted_f_measure(pred: np.ndarray, gt: np.ndarray) -> float:
    """计算加权F-measure（分割领域权威指标，抗不平衡）"""
    pred_flat, gt_flat = preprocess_mask(pred, gt)
    return f1_score(gt_flat, pred_flat, average='weighted')


def compute_s_measure(pred: np.ndarray, gt: np.ndarray) -> float:
    """计算S-measure（结构相似性指标，医学分割常用）"""
    pred_flat, gt_flat = preprocess_mask(pred, gt)
    pred = pred_flat.reshape(pred.shape)
    gt = gt_flat.reshape(gt.shape)
    return metrics.structural_similarity(gt, pred, data_range=1)


def compute_e_measure(pred: np.ndarray, gt: np.ndarray) -> float:
    """计算E-measure（增强对齐指标，分割任务核心）"""
    pred_flat, gt_flat = preprocess_mask(pred, gt)
    tp = np.sum(pred_flat & gt_flat)
    tn = np.sum((1 - pred_flat) & (1 - gt_flat))
    fp = np.sum(pred_flat & (1 - gt_flat))
    fn = np.sum((1 - pred_flat) & gt_flat)

    if (tp + fp) == 0 or (tp + fn) == 0:
        return 1.0
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    beta = 1.0
    e_measure = (1 + beta**2) * (precision * recall) / (beta**2 * precision + recall)
    return e_measure


def compute_dataset_metrics(pred_list: list, gt_list: list) -> dict:
    """
    批量计算测试集9项指标（含均值指标mDice/mIoU/mean E-measure）
    :param pred_list: 预测掩码列表，每个元素为 (H,W) 数组/张量
    :param gt_list: 真实掩码列表，每个元素为 (H,W) 数组/张量
    :return: 所有指标的字典，key对应指标名，value为指标值
    """
    jaccard_list, dice_list, assd_list = [], [], []
    mae_list, wf_list, s_list, e_list = [], [], [], []

    for pred, gt in zip(pred_list, gt_list):
        jaccard_list.append(compute_jaccard(pred, gt))
        dice_list.append(compute_dice(pred, gt))
        assd_list.append(compute_assd(pred, gt))
        mae_list.append(compute_mae(pred, gt))
        wf_list.append(compute_weighted_f_measure(pred, gt))
        s_list.append(compute_s_measure(pred, gt))
        e_list.append(compute_e_measure(pred, gt))

    metrics_dict = {
        "Jaccard(IoU)": np.mean(jaccard_list),
        "Dice": np.mean(dice_list),
        "ASSD": np.mean(assd_list),
        "mDice": np.mean(dice_list),
        "mIoU": np.mean(jaccard_list),
        "weighted_F_measure": np.mean(wf_list),
        "S_measure": np.mean(s_list),
        "mean_E_measure": np.mean(e_list),
        "MAE": np.mean(mae_list)
    }
    return metrics_dict


def binary_loader(path):
    with open(path, 'rb') as f:
        img = Image.open(f).convert('L')
        img = F.resize(img, (256, 256), interpolation=InterpolationMode.BICUBIC)
        img = np.array(img)
        return img


def inference(image_path, gt_path, model_type='SAM2-UNet', checkpoint_path=None):
    """
    使用指定网络在测试集上推理，返回预测 mask 列表。
    :param image_path: 测试图像列表 yaml
    :param gt_path: 测试标注列表 yaml
    :param model_type: 'SAM2-UNet' 或 'UNet'
    :param checkpoint_path: 模型权重 .pth 路径
    """
    if checkpoint_path is None:
        raise ValueError("checkpoint_path is required for inference")
    pred_list = []
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # dataset = FullDataset(image_path, gt_path, 256, mode='test')
    dataset  = CAMUSDataset('./Image-segmentation/dataset/CAMUS/image_dataset.hdf5',256,mode='test')
    # dataset = JNUIFMDataset('./Image-segmentation/dataset/JNU-IFM/image_mha','./Image-segmentation/dataset/JNU-IFM/label_mha',256, mode='test')





    test_loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=8)

    if model_type == 'SAM2-UNet':
        model = ImageSegmentation()
        model.load_state_dict(torch.load(checkpoint_path, weights_only=True, map_location=device), strict=True)
    elif model_type == 'UNet':
        model = UNet(in_channels=3, out_channels=1)
        model.load_state_dict(torch.load(checkpoint_path, map_location=device), strict=True)
    else:
        raise ValueError(f"Unknown model_type: {model_type}, use 'SAM2-UNet' or 'UNet'")

    model.eval()
    model = model.to(device)

    for i, (_, batch) in enumerate(test_loader):
        with torch.no_grad():
            image = batch['image'].to(device)
            target = batch['label'].to(device)
            res, _ = model(image, target)
            res = res.sigmoid().data.cpu()
            res = res.numpy().squeeze(0).squeeze(0)
            binary_pred = (res > 0.5).astype(np.int64)
            res = (binary_pred * 255).astype(np.uint8)
            pred_list.append(res)
    return pred_list

def inference_camus(camus_hdf5_path, model_type='SAM2-UNet', checkpoint_path=None, img_size=256):
    """
    专门用于CAMUS数据集的推理函数
    :param camus_hdf5_path: CAMUS数据集的hdf5文件路径
    :param model_type: 'SAM2-UNet' 或 'UNet'
    :param checkpoint_path: 模型权重路径
    :param img_size: 图像尺寸
    :return: pred_list (预测掩码列表), gt_list (真实掩码列表)
    """
    if checkpoint_path is None:
        raise ValueError("checkpoint_path is required for inference")
    
    pred_list = []
    gt_list = []
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 加载CAMUS数据集
    dataset = CAMUSDataset(camus_hdf5_path, img_size, mode='test')
    test_loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=8)

    # 加载模型
    if model_type == 'SAM2-UNet':
        model = ImageSegmentation()
        model.load_state_dict(torch.load(checkpoint_path, weights_only=True, map_location=device))
    elif model_type == 'UNet':
        model = UNet(in_channels=3, out_channels=1)
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    else:
        raise ValueError(f"Unknown model_type: {model_type}, use 'SAM2-UNet' or 'UNet'")

    model.eval()
    model = model.to(device)

    # 推理并收集预测和真实掩码
    with torch.no_grad():
        for name,batch in test_loader:
            image = batch['image'].to(device)
            target = batch['label'].to(device)
            
            # 模型推理
            if model_type == 'SAM2-UNet':
                res, _ = model(image, target)
            else:  # UNet
                res, _ = model(image)
            
            # 后处理预测结果
            res = res.sigmoid().data.cpu()
            # print(res.shape)
            res = res.numpy().squeeze(0).squeeze(0)  # (256, 256)
            binary_pred = (res > 0.5).astype(np.uint8)
            pred_list.append(binary_pred)
            
            # 处理真实标签
            gt = target.detach().cpu().numpy().squeeze(0).squeeze(0)
            gt = (gt > 0).astype(np.uint8)
            gt_list.append(gt)

    return pred_list, gt_list


def inference_standard(image_path, gt_path, model_type='SAM2-UNet', checkpoint_path=None):
    """
    用于普通数据集（如FPIC）的推理函数
    :param image_path: 测试图像列表yaml
    :param gt_path: 测试标注列表yaml
    :param model_type: 'SAM2-UNet' 或 'UNet'
    :param checkpoint_path: 模型权重路径
    :return: pred_list (预测掩码列表)
    """
    if checkpoint_path is None:
        raise ValueError("checkpoint_path is required for inference")
    pred_list = []
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 加载普通数据集
    dataset = FullDataset(image_path, gt_path, 256, mode='test')
    test_loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=8)

    # 加载模型
    if model_type == 'SAM2-UNet':
        model = ImageSegmentation()
        model.load_state_dict(torch.load(checkpoint_path, weights_only=True, map_location=device))
    elif model_type == 'UNet':
        model = UNet(in_channels=3, out_channels=1)
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    else:
        raise ValueError(f"Unknown model_type: {model_type}, use 'SAM2-UNet' or 'UNet'")

    model.eval()
    model = model.to(device)

    # 推理
    for i, (_, batch) in enumerate(test_loader):
        with torch.no_grad():
            image = batch['image'].to(device)
            target = batch['label'].to(device)
            res, _ = model(image, target)
            res = res.sigmoid().data.cpu()
            res = res.numpy().squeeze(0).squeeze(0)
            binary_pred = (res > 0.5).astype(np.uint8)
            pred_list.append(binary_pred)
    return pred_list

def ConvertintoList(image_root, gt_root, model_type='SAM2-UNet', checkpoint_path=None, dataset_type='standard'):
    """
    统一的列表转换函数，支持不同数据集类型
    :param image_root: 测试图像yaml/ CAMUS hdf5路径
    :param gt_root: 测试标注yaml/ None (CAMUS)
    :param model_type: 模型类型
    :param checkpoint_path: 模型权重路径
    :param dataset_type: 'standard' (普通数据集) / 'camus' (CAMUS数据集)
    :return: pred_list, gt_list
    """
    if dataset_type == 'camus':
        # CAMUS数据集：直接从inference获取pred和gt
        pred_list, gt_list = inference_camus(
            camus_hdf5_path=image_root,  # CAMUS时image_root为hdf5路径
            model_type=model_type,
            checkpoint_path=checkpoint_path
        )
    else:
        # 普通数据集：加载GT + 推理获取pred
        gt_list = []
        with open(gt_root, 'r') as yaml_file:
            gts = yaml.load(yaml_file, Loader=yaml.FullLoader)
        for gt in gts:
            gt_list.append(binary_loader(gt))
        pred_list = inference_standard(
            image_root,
            gt_root,
            model_type=model_type,
            checkpoint_path=checkpoint_path
        )
    return pred_list, gt_list

# ------------------- 可配置：数据集 + 网络 -------------------
BASE = './Image-segmentation'

METRICS_CONFIGS = [
    {
        "name": "FPIC",
        "dataset_type": "standard",
        "img_yaml": f"{BASE}/data/FPIC/test/img.yaml",
        "gt_yaml": f"{BASE}/data/FPIC/test/ann.yaml",
        "model_type": "SAM2-UNet",
        "checkpoint": f"{BASE}/output/FPIC/checkpoint/Seg-100.pth",
    },
    {
        "name": "FPIC",
        "dataset_type": "standard",
        "img_yaml": f"{BASE}/data/FPIC/test/img.yaml",
        "gt_yaml": f"{BASE}/data/FPIC/test/ann.yaml",
        "model_type": "UNet",
        "checkpoint": f"{BASE}/output/FPIC_unet/checkpoint/UNet-100.pth",
    },
    {
        "name": "CAMUS",
        "dataset_type": "camus",
        "img_yaml": f"{BASE}/dataset/CAMUS/image_dataset.hdf5",  # CAMUS的hdf5文件路径
        "gt_yaml": None,  # CAMUS不需要gt yaml
        "model_type": "SAM2-UNet",
        "checkpoint": f"{BASE}/output/CAMUS/checkpoint/Seg-100.pth",
    },
    {
        "name": "CAMUS",
        "dataset_type": "camus",
        "img_yaml": f"{BASE}/dataset/CAMUS/image_dataset.hdf5",
        "gt_yaml": None,
        "model_type": "UNet",
        "checkpoint": f"{BASE}/output/CAMUS_unet/checkpoint/UNet-100.pth",
    },
]


def run_metrics_for_config(cfg):
    """对单条配置跑推理并计算 9 项指标，返回指标字典。"""
    pred_list, gt_list = ConvertintoList(
        cfg["img_yaml"],
        cfg["gt_yaml"],
        model_type=cfg["model_type"],
        checkpoint_path=cfg["checkpoint"],
        dataset_type=cfg["dataset_type"]
    )
    result = compute_dataset_metrics(pred_list, gt_list)
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="医学图像分割指标：支持多数据集、多网络配置")
    parser.add_argument("--config-index", type=int, default=None,
                        help="只跑 METRICS_CONFIGS 中该索引的配置（0-based），不传则跑全部")
    parser.add_argument("--dataset", type=str, default=None,
                        help="覆盖：数据集名称（仅与 --model 同时使用）")
    parser.add_argument("--dataset-type", type=str, default="standard", choices=["standard", "camus"],
                        help="数据集类型：standard(普通)/camus(CAMUS专用)")
    parser.add_argument("--img-yaml", type=str, default=None, help="覆盖：测试图像yaml/CAMUS hdf5路径")
    parser.add_argument("--gt-yaml", type=str, default=None, help="覆盖：测试标注yaml（CAMUS不需要）")
    parser.add_argument("--model", type=str, default=None, choices=["SAM2-UNet", "UNet"],
                        help="覆盖：模型类型（与 --dataset 等配合单次运行）")
    parser.add_argument("--checkpoint", type=str, default=None, help="覆盖：checkpoint .pth 路径")
    args = parser.parse_args()

    if args.config_index is not None:
        configs = [METRICS_CONFIGS[args.config_index]]
    elif args.dataset is not None and args.model is not None and args.img_yaml and args.checkpoint:
        configs = [{
            "name": args.dataset,
            "dataset_type": args.dataset_type,
            "img_yaml": args.img_yaml,
            "gt_yaml": args.gt_yaml,
            "model_type": args.model,
            "checkpoint": args.checkpoint,
        }]
    else:
        configs = METRICS_CONFIGS

    for cfg in configs:
        title = f"{cfg['name']} | {cfg['model_type']} | {cfg['dataset_type']}"
        print("=" * 60)
        print(f"  {title}")
        print("=" * 60)
        try:
            result = run_metrics_for_config(cfg)
            for metric_name, metric_value in result.items():
                print(f"  {metric_name:<22}: {metric_value:.6f}")
        except Exception as e:
            print(f"  Error: {e}")
            import traceback
            traceback.print_exc()  # 打印详细错误信息
        print()


"""

# CAMUS + SAM2-UNet
python metrics.py \
--dataset CAMUS \
--dataset-type camus \
--img-yaml './Image-segmentation/dataset/CAMUS/image_dataset.hdf5' \
--model SAM2-UNet \
--checkpoint './Image-segmentation/output/CAMUS/checkpoint/Seg-70.pth'

# CAMUS + UNet
python metrics.py \
--dataset CAMUS \
--dataset-type camus \
--img-yaml './Image-segmentation/dataset/CAMUS/image_dataset.hdf5' \
--model UNet \
--checkpoint './Image-segmentation/output/CAMUS_unet/checkpoint/UNet-300.pth'



"""