import numpy as np
from scipy.ndimage import distance_transform_edt
from skimage import metrics
from sklearn.metrics import f1_score
import torch
import torch.nn.functional as F
from torchvision.transforms import InterpolationMode
from PIL import Image
import yaml
from model2 import ImageSegmentation
from dataset import FullDataset
from torch.utils.data import DataLoader
from LGFFM.Model import LGFFM
from dataset import FullDataset,CAMUSTestDataset,JNUIFMTestDataset
from skimage import metrics
from scipy import ndimage
np.set_printoptions(threshold = np.inf)
class MedicalSegMetrics:
    def __init__(self, num_classes=4, spacing=(1.0, 1.0)):
        """
        初始化医学分割指标计算器
        :param num_classes: 类别数（4分类默认4）
        :param spacing: 像素物理间距，格式为 (dx, dy)，用于ASSD计算
        """
        self.num_classes = num_classes
        self.spacing = spacing
        # 存储每个批次的指标结果
        self.reset()

    def reset(self):
        """重置指标缓存"""
        self.iou_per_class = np.zeros(self.num_classes)
        self.dice_per_class = np.zeros(self.num_classes)
        self.assd_per_class = np.zeros(self.num_classes)
        self.mae_per_batch = []
        self.s_measure_per_batch = []
        self.e_measure_per_batch = []
        self.weighted_f_per_batch = []
        self.sample_count = 0

    @staticmethod
    def _one_hot_encode(mask, num_classes):
        """
        将类别索引掩码转为独热编码
        :param mask: [H, W] 或 [B, H, W]
        :param num_classes: 类别数
        :return: 独热编码 [B, C, H, W]（输入为[H,W]时B=1）
        """
        if len(mask.shape) == 2:
            mask = mask[np.newaxis, ...]  # [1, H, W]
        B, H, W = mask.shape
        one_hot = np.zeros((B, num_classes, H, W), dtype=np.float32)
        for c in range(num_classes):
            one_hot[:, c, :, :] = (mask == c).astype(np.float32)
        return one_hot

    def _compute_single_class_iou_dice(self, pred_onehot, gt_onehot, class_idx):
        """计算单个类别的IoU和Dice"""
        pred = pred_onehot[:, class_idx, :, :].flatten()
        gt = gt_onehot[:, class_idx, :, :].flatten()
        
        intersection = np.sum(pred * gt)
        union = np.sum(pred) + np.sum(gt) - intersection
        
        # 处理空类别（避免除以0）
        iou = intersection / (union + 1e-8)
        dice = 2 * intersection / (np.sum(pred) + np.sum(gt) + 1e-8)
        return iou, dice

    def _compute_assd(self, pred_mask, gt_mask, spacing):
        """
        计算单个类别的ASSD（Average Symmetric Surface Distance）
        :param pred_mask: [H, W] 二值掩码（单个类别）
        :param gt_mask: [H, W] 二值掩码（单个类别）
        :param spacing: 像素间距 (dx, dy)
        :return: ASSD值（空类别返回0）
        """
        # 转为二值掩码（确保只有0/1）
        pred_bin = (pred_mask > 0).astype(np.uint8)
        gt_bin = (gt_mask > 0).astype(np.uint8)
        
        # 空类别处理
        if np.sum(pred_bin) == 0 or np.sum(gt_bin) == 0:
            return 0.0
        
        # 计算距离变换
        pred_dist = distance_transform_edt(1 - pred_bin, sampling=spacing)
        gt_dist = distance_transform_edt(1 - gt_bin, sampling=spacing)
        
        # 提取边界像素的距离
        pred_boundary = pred_bin * gt_dist
        gt_boundary = gt_bin * pred_dist
        
        # 计算ASSD
        assd = (np.sum(pred_boundary) + np.sum(gt_boundary)) / (np.sum(pred_bin) + np.sum(gt_bin))
        return assd

    def _compute_s_measure(self, pred_mask, gt_mask):
        """计算S-measure（结构相似性）"""
        # 转为二值掩码（单类别），适配S-measure计算逻辑
        pred_bin = (pred_mask > 0).astype(np.float32)
        gt_bin = (gt_mask > 0).astype(np.float32)
        return metrics.structural_similarity(gt_bin, pred_bin, data_range=1.0)

    def _compute_e_measure(self, pred_mask, gt_mask):
        """计算E-measure（Enhanced Alignment Measure）"""
        pred_bin = (pred_mask > 0).astype(np.float32)
        gt_bin = (gt_mask > 0).astype(np.float32)
        
        # 计算对齐矩阵
        align_matrix = 2 * (gt_bin * pred_bin) / (gt_bin + pred_bin + 1e-8)
        # 计算全局均值
        mu_pred = np.mean(pred_bin)
        mu_gt = np.mean(gt_bin)
        # E-measure核心计算
        e = 1 - np.mean(np.abs(align_matrix - 2 * mu_pred * mu_gt / (mu_pred**2 + mu_gt**2 + 1e-8)))
        return e

    def _compute_weighted_f_measure(self, pred_mask, gt_mask, beta=1):
        """计算Weighted F-measure（加权F值）"""
        pred_bin = (pred_mask > 0).astype(np.float32)
        gt_bin = (gt_mask > 0).astype(np.float32)
        
        tp = np.sum(pred_bin * gt_bin)
        fp = np.sum(pred_bin * (1 - gt_bin))
        fn = np.sum((1 - pred_bin) * gt_bin)
        
        # 加权F-measure公式
        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        f_measure = (1 + beta**2) * precision * recall / (beta**2 * precision + recall + 1e-8)
        return f_measure

    def update(self, pred, gt):
        """
        更新指标缓存（支持批量输入）
        :param pred: 预测掩码 [B, H, W] (LongTensor/numpy)
        :param gt: 真实掩码 [B, H, W] (LongTensor/numpy)
        """
        # 转换为numpy数组（兼容PyTorch张量）
        if isinstance(pred, torch.Tensor):
            pred = pred.cpu().numpy()
        if isinstance(gt, torch.Tensor):
            gt = gt.cpu().numpy()
        
        B, H, W = pred.shape
        self.sample_count += B
        
        # 1. 独热编码（用于逐类别计算）
        pred_onehot = self._one_hot_encode(pred, self.num_classes)
        gt_onehot = self._one_hot_encode(gt, self.num_classes)
        
        # 逐类别计算IoU、Dice、ASSD
        for c in range(self.num_classes):
            # IoU & Dice
            iou, dice = self._compute_single_class_iou_dice(pred_onehot, gt_onehot, c)
            self.iou_per_class[c] += iou * B
            self.dice_per_class[c] += dice * B
            
            # ASSD（逐样本计算后平均）
            assd_sum = 0
            for b in range(B):
                assd_sum += self._compute_assd(pred_onehot[b, c], gt_onehot[b, c], self.spacing)
            self.assd_per_class[c] += assd_sum
        
        # 逐样本计算MAE、S-measure、E-measure、Weighted F-measure
        for b in range(B):
            # MAE（逐像素绝对误差均值）
            mae = np.mean(np.abs(pred[b] - gt[b]))
            self.mae_per_batch.append(mae)
            
            # 针对每个类别计算结构类指标，再取平均（4分类适配）
            s_measure_sum = 0
            e_measure_sum = 0
            weighted_f_sum = 0
            valid_classes = 0
            
            for c in range(self.num_classes):
                pred_c = (pred[b] == c).astype(np.float32)
                gt_c = (gt[b] == c).astype(np.float32)
                if np.sum(gt_c) > 0:  # 仅计算有真实标注的类别
                    s_measure_sum += self._compute_s_measure(pred_c, gt_c)
                    e_measure_sum += self._compute_e_measure(pred_c, gt_c)
                    weighted_f_sum += self._compute_weighted_f_measure(pred_c, gt_c)
                    valid_classes += 1
            
            # 无有效类别时取0
            valid_classes = max(valid_classes, 1)
            self.s_measure_per_batch.append(s_measure_sum / valid_classes)
            self.e_measure_per_batch.append(e_measure_sum / valid_classes)
            self.weighted_f_per_batch.append(weighted_f_sum / valid_classes)

    def compute(self):
        """计算最终的9项指标"""
        # 1. 逐类别IoU和Dice
        iou_per_class = self.iou_per_class / self.sample_count
        dice_per_class = self.dice_per_class / self.sample_count
        
        # 2. mIoU（平均IoU）和mDice（平均Dice）
        miou = np.mean(iou_per_class)
        mdice = np.mean(dice_per_class)
        
        # 3. ASSD（逐类别平均）
        assd_per_class = self.assd_per_class / self.sample_count
        massd = np.mean(assd_per_class)
        
        # 4. MAE（所有样本平均）
        mae = np.mean(self.mae_per_batch)
        
        # 5. S-measure（所有样本平均）
        s_measure = np.mean(self.s_measure_per_batch)
        
        # 6. mean_E_measure（所有样本平均）
        mean_e_measure = np.mean(self.e_measure_per_batch)
        
        # 7. weighted_F_measure（所有样本平均）
        weighted_f_measure = np.mean(self.weighted_f_per_batch)
        
        # 整理结果
        metrics_result = {
            "IoU_per_class": iou_per_class,          # [类0, 类1, 类2, 类3]
            "Dice_per_class": dice_per_class,        # [类0, 类1, 类2, 类3]
            "ASSD_per_class": assd_per_class,        # [类0, 类1, 类2, 类3]
            "mIoU": miou,                            # 平均IoU
            "mDice": mdice,                          # 平均Dice
            "mASSD": massd,
            "weighted_F_measure": weighted_f_measure,
            "S_measure": s_measure,
            "mean_E_measure": mean_e_measure,
            "MAE": mae
        }
        return metrics_result

def predict_step(logits):
    pixel_prob = F.softmax(logits, dim=1)
    pixel_pred = torch.argmax(pixel_prob, dim=1)
    return pixel_pred

def TestCAMUS(hdf_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset  = CAMUSTestDataset(hdf_path,256,mode='test')
    test_loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=8)
    model = ImageSegmentation()
    model.load_state_dict(torch.load('/data/Student-24/MaXiao/Image-segmentation/output/CAMUS/checkpoint/Seg-40.pth'), strict=True)
    model.eval()
    model = model.to(device)

    metrics_calculator = MedicalSegMetrics(num_classes=4, spacing=(0.5, 0.5))  # 医学图像真实间距

    for i, batch in enumerate(test_loader):
        with torch.no_grad():
            image = batch['image']
            image = image.to(device)
            target = batch['label']
            target = target.to(device)

            pred,_ = model(image,target)
            pred = predict_step(pred)

            metrics_calculator.update(pred,target)
    
    result = metrics_calculator.compute()
    return result

def TestJNUIFM(base_img_path,base_mask_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset  = JNUIFMTestDataset(base_img_path,base_mask_path,256,mode='test')
    test_loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=8)
    model = ImageSegmentation()
    model.load_state_dict(torch.load('/data/Student-24/MaXiao/Image-segmentation/output/JNU-IFM/checkpoint/Seg-70.pth'), strict=True)
    model.eval()
    model = model.to(device)

    metrics_calculator = MedicalSegMetrics(num_classes=3, spacing=(0.5, 0.5))  # 医学图像真实间距

    for i, batch in enumerate(test_loader):
        with torch.no_grad():
            image = batch['image']
            image = image.to(device)
            target = batch['label']
            target = target.to(device)

            pred,_ = model(image,target)
            pred = predict_step(pred)
            print(pred[:128,:128])

            metrics_calculator.update(pred,target)
            break
    
    result = metrics_calculator.compute()
    return result



    

# ------------------- 测试示例（可直接运行验证） -------------------
if __name__ == "__main__":
    # 将测试数据集和模型预测结果转为列表
    result = TestCAMUS('/data/Student-24/MaXiao/Image-segmentation/dataset/CAMUS/image_dataset.hdf5')
    # result = TestJNUIFM('/data/Student-24/MaXiao/Image-segmentation/dataset/JNU-IFM/image_mha','/data/Student-24/MaXiao/Image-segmentation/dataset/JNU-IFM/label_mha')

    
    
    # 打印结果（格式化输出，清晰直观）
    print("="*50)
    print("医学图像分割测试集9项指标计算结果")
    print("="*50)
    print("===== 4分类医学图像分割评估指标 =====")
    for key, value in result.items():
        if "per_class" in key:
            print(f"{key}: {np.round(value, 4)}")
        else:
            print(f"{key}: {np.round(value, 4)}")
    