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
from model2 import ImageSegmentation
from torchinfo import summary
import json
import base64
import zlib
from io import BytesIO

np.set_printoptions(threshold = np.inf)
def calculate_fps(model,warmup=50, test_times=200):
    """
    计算模型推理FPS，精准无误差
    :param warmup: 预热次数（忽略前N次的初始化耗时）
    :param test_times: 测试次数（多次取平均，提升精度）
    :return: FPS值、单张推理耗时(ms)
    """
    model.eval()
    x1 = torch.randn(1,3,256,256).to('cuda')
    x2 = torch.randn(1,1,256,256).to('cuda')
    total_time = 0.0
    
    # ✅ 步骤1：预热推理（跳过GPU初始化/算子编译耗时，关键！）
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(x1,x2)
    
    # 计时
    torch.cuda.synchronize()  # 确保所有CUDA操作完成
    # ✅ 步骤2：正式测速（多次推理取平均）
    with torch.no_grad():
        start_time = time.time()
        for _ in range(test_times):
            _ = model(x1,x2)
        torch.cuda.synchronize()
        total_time = time.time() - start_time
    
    # 计算FPS和单张耗时
    fps = test_times / total_time  # 总次数 / 总耗时 = FPS
    latency = (total_time / test_times) * 1000  # 单张耗时，单位ms
    return fps, latency

def mha_to_png(mha_path, output_dir=None):
    """
    将MHA文件转换为PNG图像序列
    
    参数:
        mha_path: MHA文件路径
        output_dir: 输出目录路径，如果为None则创建与MHA文件同名的文件夹
    """
    # 读取MHA文件
    try:
        image = sitk.ReadImage(mha_path)
        array = sitk.GetArrayFromImage(image)  # 转换为numpy数组
    except Exception as e:
        print(f"读取MHA文件失败: {e}")
        return

    filename = str(mha_path).split('/')[-1].split('.')[0]
    # 设置输出目录
    mha_path = Path(mha_path)
    if output_dir is None:
        output_dir = mha_path.parent / mha_path.stem
    else:
        output_dir = Path(output_dir)
    
    
    # 创建输出目录
    output_dir.mkdir(parents=True, exist_ok=True)

    # 归一化图像数据到0-255范围
    array = ((array - array.min()) * (255.0 / (array.max() - array.min()))).astype(np.uint8)

    # 转换每个切片为PNG
    """
    for i, slice_2d in enumerate(array):
        # 转换为PIL图像
        img = Image.fromarray(slice_2d)
        
        # 保存为PNG
        output_path = output_dir / f"{filename}_slice_{i+1:04d}.png"
        img.save(output_path)
        print(f"已保存: {output_path}")
    """

    """
    # 仅将array的第一张切片转换为图片
    img = Image.fromarray(array[0])
    output_path = output_dir / f"{filename}.png"
    img.save(output_path)
    print(f"已保存: {output_path}")
    """

    
    # 将array转换为一张图片
    img = Image.fromarray(array)
    output_path = output_dir / f"{filename}.png"
    img.save(output_path)
    print(f"已保存: {output_path}")
    

def batch_convert_mha_to_png(input_dir, output_dir=None):
    """
    批量转换目录中的所有MHA文件
    
    参数:
        input_dir: 包含MHA文件的输入目录
        output_dir: 输出目录，如果为None则在输入目录下创建对应的子目录
    """
    input_dir = Path(input_dir)
    
    # 查找所有MHA文件
    mha_files = list(input_dir.glob("*.mha"))
    if not mha_files:
        print(f"在 {input_dir} 中未找到MHA文件")
        return

    # 转换每个MHA文件
    for mha_file in mha_files:
        print(f"\n处理文件: {mha_file}")
        if output_dir is None:
            mha_to_png(mha_file)
        else:
            output_subdir = Path(output_dir) #/ mha_file.stem
            mha_to_png(mha_file, output_subdir)
        
        

def separate_images(source_dir, target_img_dir='images', target_label_dir='masks'):
    """
    分离img和label图片
    
    参数:
        source_dir: 源文件夹路径
        target_img_dir: 目标图片文件夹名称
        target_label_dir: 目标标签文件夹名称
    """
    # 创建目标文件夹
    img_dir = Path(source_dir) / target_img_dir
    label_dir = Path(source_dir) / target_label_dir
    
    img_dir.mkdir(exist_ok=True)
    label_dir.mkdir(exist_ok=True)
    
    # 遍历源文件夹中的所有文件
    for file_path in Path(source_dir).glob('*.png'):
        if 'ann' in file_path.name.lower():  # 如果文件名包含ann（不区分大小写）
            # 移动到labels文件夹
            shutil.move(str(file_path), str(label_dir / file_path.name))
            print(f"移动标签图片: {file_path.name}")
        else:
            # 移动到images文件夹
            shutil.move(str(file_path), str(img_dir / file_path.name))
            print(f"移动普通图片: {file_path.name}")
    
    print(f"\n分离完成！")
    print(f"普通图片保存在: {img_dir}")
    print(f"标签图片保存在: {label_dir}")

def read_hdf5_file(file_path):
    """
    读取HDF5文件中的数据,并将其保存为png图像文件
    
    参数:
        file_path: HDF5文件路径
    """
    with h5py.File(file_path, "r") as h5_file:
        # 遍历所有数据集（根据需求也可指定单个，比如只处理 train 2ch frames）
        for dataset_name in h5_file.keys():
            # 读取数据集为 numpy 数组
            data = h5_file[dataset_name][:]  # (900, 384, 384, 1) 形状
            
            
            if "masks" in dataset_name:
                # 转换逻辑：3→255，0→0（int32 转 uint8）
                data = np.where(data == 3, 255, data).astype(np.uint8)
            else:
                # 如果是 frames 数据集（float32，范围可能有负数），可做归一化（可选操作，根据需求决定）
                # 示例：归一化到 [0, 255]（如需保留原始信息也可跳过）
                data = (data - data.min()) / (data.max() - data.min() + 1e-8)  # 避免除零
                data = (data * 255).astype(np.uint8)
            
            # 处理单通道维度（(384,384,1) → (384,384)）
            if data.shape[-1] == 1:
                data = data.squeeze(-1)  # 挤掉最后一个通道维度

            base_path = os.path.join('./LGFFM/dataset/CAMUS',dataset_name)
            os.makedirs(base_path, exist_ok=True)
            # 6. 逐个样本保存为 PNG
            for i in range(data.shape[0]):
                img = Image.fromarray(data[i]).convert('L')  # 转换为灰度图像
                # 保存路径示例：dataset名称_第i张.png
                save_path = os.path.join(base_path, f"{i + 1}.png") #f"{dataset_name}_sample_{i}.png"
                img.save(save_path)
            print(f"已保存 {dataset_name}")

def masking(image):
    # Convert image to grayscale
    imgray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    ret, thresh = cv2.threshold(imgray, 127, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    ellipse = cv2.fitEllipse(contours[0])
    return cv2.ellipse(image, ellipse, (255,255,255), -1)

def save_image_paths_to_yaml(folder_path, output_file):
    """
    获取文件夹中所有PNG图片路径并保存为YAML文件
    
    Args:
        folder_path (str): 要扫描的文件夹路径
        output_file (str): 输出的YAML文件路径
    """
    # 获取所有PNG文件的路径
    image_paths = []
    folder_path = Path(folder_path)
    
    # 遍历文件夹中的所有文件
    for file_path in folder_path.rglob('*'):#.rglob('*.png'):
        # 将路径转换为绝对路径
        abs_path = str(file_path.absolute())
        image_paths.append(abs_path)
    
    # 按字母顺序排序
    image_paths.sort()
    print(len(image_paths))

    # 保存为YAML文件
    with open(output_file, 'w') as f:
        yaml.dump(image_paths, f, default_flow_style=False, allow_unicode=True)


def decode_bitmap_mask(bitmap_data, origin, img_size=(768, 768), use_rectangle=True):
    """
    解码bitmap掩码数据并还原到原始图片尺寸的二值图中
    新增use_rectangle参数：True=生成矩形掩码，False=生成原始像素级掩码
    :param bitmap_data: Base64编码的压缩掩码数据
    :param origin: 掩码左上角坐标 [x, y]
    :param img_size: 原始图片尺寸 (width, height)
    :param use_rectangle: 是否生成矩形掩码
    :return: 完整图片尺寸的二值掩码数组（1=目标，0=背景）
    """
    # 1. Base64解码
    decoded_bytes = base64.b64decode(bitmap_data)
    
    # 2. 解压（zlib解压，适配datasetninja的压缩格式）
    try:
        decompressed = zlib.decompress(decoded_bytes)
    except zlib.error:
        decompressed = decoded_bytes
    
    # 3. 将解压后的二进制数据转为掩码矩阵（按位存储）
    mask_flat = np.frombuffer(decompressed, dtype=np.uint8)
    mask_bits = np.unpackbits(mask_flat)
    mask_pixel_count = len(mask_bits)
    
    # 4. 精准计算掩码宽高
    x_origin = origin[0]
    max_possible_width = img_size[0] - x_origin
    mask_width = min(max_possible_width, int(np.sqrt(mask_pixel_count)))
    mask_height = (mask_pixel_count + mask_width - 1) // mask_width

    # 5. 创建完整图片尺寸的空白掩码
    full_mask = np.zeros((img_size[1], img_size[0]), dtype=np.uint8)
    x_start, y_start = origin
    x_end = min(x_start + mask_width, img_size[0])
    y_end = min(y_start + mask_height, img_size[1])

    # 核心修改：根据use_rectangle选择生成矩形掩码或原始掩码
    if use_rectangle:
        # 矩形掩码：将整个矩形区域设为255（白色）
        full_mask[y_start:y_end, x_start:x_end] = 255
    else:
        # 原始像素级掩码
        mask_bits = mask_bits[:mask_width * mask_height]
        mask = mask_bits.reshape((mask_height, mask_width)).astype(np.uint8)
        valid_mask = mask[:y_end - y_start, :x_end - x_start]
        full_mask[y_start:y_end, x_start:x_end] = valid_mask * 255
    
    return full_mask

def transformJsonintoMask(json_path,base_path):
    json_names = os.listdir(json_path)
    for idx,json_name in enumerate(json_names):
        with open(os.path.join(json_path,json_name), 'r', encoding='utf-8') as file:
            json_data = json.load(file)
        # 原始图片尺寸
        img_width = json_data["size"]["width"]
        img_height = json_data["size"]["height"]
        
        # 创建合并后的掩码（所有元器件叠加）
        merged_mask = np.zeros((img_height, img_width), dtype=np.uint8)
        
        # 遍历每个标注的元器件
        for obj in json_data["objects"]:
            if obj["geometryType"] == "bitmap":
                # 解码单个元器件的掩码
                mask = decode_bitmap_mask(
                    bitmap_data=obj["bitmap"]["data"],
                    origin=obj["bitmap"]["origin"],
                    img_size=(img_width, img_height)
                )
    
                # 合并到总掩码（叠加）
                merged_mask = np.maximum(merged_mask, mask)
        
        # 保存合并后的掩码（所有电容）
        merged_mask_img = Image.fromarray(merged_mask)
        json_name = json_name.split('.')[0]
        save_path = os.path.join(base_path,f'{json_name}.png')
        merged_mask_img.save(save_path)
        print(f"已保存合并后的电容掩码:{save_path}")

def batch_rename_images(folder_path, start_num=1, ext='png'):
    """
    批量重命名文件夹中的图片，按顺序命名为1.png, 2.png...
    
    :param folder_path: 图片所在文件夹路径
    :param start_num: 起始序号（默认从1开始）
    :param ext: 图片扩展名（默认png，可改为jpg等）
    """
    # 获取文件夹内所有指定扩展名的图片
    image_files = [f for f in os.listdir(folder_path)
                   if f.lower().endswith(f'.{ext}')
                   and os.path.isfile(os.path.join(folder_path, f))]
    
    # 按原始文件名排序（可选，如需按修改时间排序可替换为os.path.getmtime）
    image_files.sort()
    
    # 批量重命名
    for idx, filename in enumerate(image_files, start=start_num):
        # 旧文件完整路径
        old_path = os.path.join(folder_path, filename)
        # 新文件名
        new_filename = f"{idx}.{ext}"
        new_path = os.path.join(folder_path, new_filename)
        
        # 避免文件名冲突（如果新文件名已存在，自动递增）
        counter = 1
        while os.path.exists(new_path):
            new_filename = f"{idx}_{counter}.{ext}"
            new_path = os.path.join(folder_path, new_filename)
            counter += 1
        
        # 执行重命名
        os.rename(old_path, new_path)
        print(f"重命名完成：{filename} → {new_filename}")
    
    print(f"共处理 {len(image_files)} 张图片")



if __name__ == '__main__': 
    """
    # 替换为你的图片文件夹路径
    target_folder = "./Image-segmentation/dataset/FICS-PCB/mask"
    # 调用重命名函数
    batch_rename_images(target_folder, start_num=1, ext='png')
    """

    """
    #将json掩码转为图片
    json_path = './Image-segmentation/dataset/FPICAll/train/ann'
    base_path = './Image-segmentation/dataset/FPICAll/train/mask'
    transformJsonintoMask(json_path,base_path)
    """
    
    

    """
    #计算模型参数
    model = ImageSegmentation()
    model.to('cuda')
    # 1. 获取输入
    x1 = torch.randn(1, 3, 256, 256).to('cuda')
    x2 = torch.randn(1, 1, 256, 256).to('cuda')


    flops, params = profile(model, inputs=(x1,x2,), verbose=False)
    flops, params = clever_format([flops, params], "%.2f")

    # 4. 输出结果
    print(f"模型FLOPs: {flops}")

    trainable_params = 0    # 可训练参数量
    frozen_params = 0       # 冻结参数量

    for param in model.parameters():
        num_params = param.numel()  # 计算当前参数张量的元素总数
        if param.requires_grad:
            trainable_params += num_params
        else:
            frozen_params += num_params

    fps,latency = calculate_fps(model)
    # 3. 结果输出（转 K/M/G 单位，更易读）
    print(f"模型总参数量: {trainable_params + frozen_params:,}")
    print(f"可训练参数量: {trainable_params:,} ({trainable_params/1e6:.2f} M)")
    print(f"冻结参数量: {frozen_params:,} ({frozen_params/1e6:.2f} M)")
    print(f"可训练参数占比: {trainable_params/(trainable_params+frozen_params)*100:.2f}%")
    print(f"推理FPS        : {fps:.2f} frame/s")
    #print(f"单张推理耗时   : {latency:.2f} ms")
    """
    

    
    # 获取文件夹中所有PNG图片路径并保存为YAML文件
    input_folder = './Image-segmentation/dataset/FPIC/patch/mask'  # 修改为你的文件夹路径
    output_yaml = './Image-segmentation/data/FPIC/train/ann.yaml'  # 输出的YAML文件名
    save_image_paths_to_yaml(input_folder, output_yaml)
    print(f"图片路径已保存到 {output_yaml}")
    
    
    
    """
    # 读取hdf5文件属性
    with h5py.File('./LGFFM/dataset/CAMUS/image_dataset.hdf5', 'r') as f:
        # 查看根目录下的组和数据集
        print("文件结构：", list(f.keys()))
        # 按需选择路径访问，比如第一个数据集  
        for key in f.keys():  
            data = f[key][:]  
            print(f"数据集 {key} 形状:", data.shape) 
            print(f"数据集 {key} 类型:", data.dtype)
            print(f"数据集 {key} 最大值:", np.max(data))
            print(f"数据集 {key} 最小值:", np.min(data))
    """
    
    """
    # 读取hdf5文件并保存为png图像文件
    read_hdf5_file('./Image-segmentation/dataset/CAMUS/image_dataset.hdf5')
    """

    """
    #分离图片与标签
    source_directory = "./LGFFM/dataset/HC-18/training_set"
    separate_images(source_directory)
    """

    """
    #读取mha文件
    batch_convert_mha_to_png('./LGFFM/dataset/JNU-IFM/label_mha','./LGFFM/dataset/JNU-IFM/masks')
    """

  
    

