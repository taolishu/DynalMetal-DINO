import torch
import os
import numpy as np
from PIL import Image
import cv2
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from torch.utils.data import DataLoader
from dataset.semi import SemiDataset
from model.semseg.dpt import DPT
from supervised import evaluate
import torch.distributed as dist
from tqdm import tqdm
import torch.nn.functional as F

# 自定义颜色映射
def create_colormap():
    colors = [(0, 0, 1), (0, 1, 1), (0, 1, 0), (1, 1, 0), (1, 0, 0)]
    return LinearSegmentedColormap.from_list('gradcam_cmap', colors, N=256)

# Grad-CAM 实现类
class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self._register_hooks()
    
    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()
            
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()
            
        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)
        
    def _compute_cam(self, class_idx):
        if self.gradients is None or self.activations is None:
            raise ValueError("请先运行前向和反向传播")
            
        pooled_gradients = torch.mean(self.gradients, dim=[0, 2, 3])
        weighted_activations = torch.zeros_like(self.activations)
        
        for i in range(self.activations.shape[1]):
            weighted_activations[:, i, :, :] = self.activations[:, i, :, :] * pooled_gradients[i]
            
        heatmap = torch.sum(weighted_activations, dim=1).squeeze(0)
        heatmap = torch.maximum(heatmap, torch.zeros_like(heatmap))
        heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
        return heatmap.cpu().numpy()
    
        # 在反向传播后立即释放内存
    def generate(self, input_tensor, class_idx):
        with torch.enable_grad():
            output = self.model(input_tensor)
            target = torch.zeros_like(output)
            target[0, class_idx, :, :] = 1
            output.backward(gradient=target)
    
        # 立即清除计算图
        heatmap = self._compute_cam(class_idx)
        del output, target
        torch.cuda.empty_cache()
        return heatmap

# 热力图可视化工具
class GradCAMVisualizer:
    def __init__(self):
        self.cmap = create_colormap()
    
    def visualize(self, heatmap, original_image, class_name, output_path=None, alpha=0.5):
        # 调整热力图大小以匹配原始图像
        heatmap_resized = cv2.resize(heatmap, (original_image.shape[1], original_image.shape[0]))
       
        # 创建可视化
        fig, ax = plt.subplots(1, 3, figsize=(18, 6))
        
        # 1. 原始图像
        ax[0].imshow(cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB))
        ax[0].set_title('Original Image')
        ax[0].axis('off')
        
        # 2. 热力图
        im = ax[1].imshow(heatmap_resized, cmap=self.cmap)
        ax[1].set_title(f'Grad-CAM Heatmap for {class_name}')
        ax[1].axis('off')
        plt.colorbar(im, ax=ax[1], fraction=0.046, pad=0.04)
        
        # 3. 叠加图像
        heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(original_image, 1 - alpha, heatmap_colored, alpha, 0)
        ax[2].imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
        ax[2].set_title(f'Overlay for {class_name}')
        ax[2].axis('off')
        
        plt.tight_layout()
        
        # 保存结果
        if output_path:
            plt.savefig(output_path, bbox_inches='tight', dpi=300)
            plt.close(fig)
        else:
            return fig

# 模型创建函数
def create_model(cfg):
    model_configs = {
        'small': {'encoder_size': 'small', 'features': 64, 'out_channels': [48, 96, 192, 384]},
        'base': {'encoder_size': 'base', 'features': 128, 'out_channels': [96, 192, 384, 768]},
        'large': {'encoder_size': 'large', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
        'giant': {'encoder_size': 'giant', 'features': 384, 'out_channels': [1536, 1536, 1536, 1536]}
    }
    
    model = DPT(**{**model_configs[cfg['backbone'].split('_')[-1]], 'nclass': cfg['nclass']})
    return model

# 图像保存函数
def simple_save_image(tensor, path):
    Image.fromarray(tensor.astype(np.uint8)).save(path)



def generate_sliding_window_gradcam(model, gradcam, original_img, class_idx, crop_size, multiplier=14):
    """
    使用滑动窗口策略生成完整图像的 Grad-CAM 热力图
    
    参数:
    model: 模型
    gradcam: GradCAM 实例
    original_img: 原始图像数组 (H, W, 3) BGR格式
    class_idx: 目标类别索引
    crop_size: 裁剪尺寸
    multiplier: 缩放乘数
    
    返回:
    full_heatmap: 完整图像的热力图
    """
    # 将原始图像转换为张量
    img_tensor = torch.from_numpy(original_img.transpose(2, 0, 1)).float() / 255.0
    img_tensor = img_tensor.unsqueeze(0).cuda()
    
    # 获取原始图像尺寸
    _, _, H, W = img_tensor.shape
    
    # 计算缩放后的尺寸
    new_H = (H * multiplier) // 14 * 14
    new_W = (W * multiplier) // 14 * 14
    
    # 创建全尺寸热力图
    full_heatmap = np.zeros((H, W), dtype=np.float32)
    count_map = np.zeros((H, W), dtype=np.float32)



    
    # 创建滑动窗口
    stride = crop_size    # 50%重叠
    grid = []
    
    # 确保覆盖整个图像，包括边缘
    for y in range(0, H, stride):
        for x in range(0, W, stride):
            # 计算窗口结束位置
            x_end = min(x + crop_size, W)
            y_end = min(y + crop_size, H)
            
            # 如果窗口大小不足350，向前取窗口
            if x_end - x < crop_size:
                x = max(0, x_end - crop_size)  # 向前取，确保窗口大小为350
                x_end = min(x + crop_size, W)
            
            if y_end - y < crop_size:
                y = max(0, y_end - crop_size)  # 向前取，确保窗口大小为350
                y_end = min(y + crop_size, H)
            
                
            grid.append((x, y, x_end, y_end))


    
    # 处理每个窗口
    for x, y, x_end, y_end in tqdm(grid, desc="处理滑动窗口", leave=False):
        # 裁剪图像块
        crop = img_tensor[:, :, y:y_end, x:x_end]
        crop_h, crop_w = crop.shape[2], crop.shape[3]
        
        # 调整尺寸到模型输入
        crop_resized = F.interpolate(crop, size=(new_H, new_W), mode='bilinear', align_corners=False)
        
        # 生成热力图
        with torch.enable_grad():
            heatmap = gradcam.generate(crop_resized, class_idx)
        
        # 调整热力图到原始裁剪尺寸
        heatmap_resized = cv2.resize(heatmap, (crop_w, crop_h))
        
        # 将热力图添加到完整图像
        full_heatmap[y:y_end, x:x_end] += heatmap_resized
        count_map[y:y_end, x:x_end] += 1
        
    
    # 平均重叠区域
    full_heatmap /= np.maximum(count_map, 1e-8)

    # ####################################################
    # # 专业级边界处理 - 关键修改
    # ####################################################
    
    # # 1. 创建精确的边界掩码
    # def create_precise_border_mask(shape, grid, border_width=1):
    #     """
    #     创建精确的边界掩码
    #     """
    #     H, W = shape
    #     border_mask = np.zeros((H, W), dtype=np.uint8)
        
    #     for (x, y, x_end, y_end) in grid:
    #         # 水平边界（上下）
    #         if y > 0:  # 上边界
    #             border_mask[y:min(y+border_width, H), x:x_end] = 1
    #         if y_end < H:  # 下边界
    #             border_mask[max(y_end-border_width, 0):y_end, x:x_end] = 1
            
    #         # 垂直边界（左右）
    #         if x > 0:  # 左边界
    #             border_mask[y:y_end, x:min(x+border_width, W)] = 1
    #         if x_end < W:  # 右边界
    #             border_mask[y:y_end, max(x_end-border_width, 0):x_end] = 1
        
    #     return border_mask
    
    # # 2. 自适应平滑
    # def adaptive_smoothing(heatmap, border_mask):
    #     """
    #     自适应边界平滑技术
    #     """
    #     # 将热力图转换为8位图像
    #     heatmap_8bit = np.uint8(255 * heatmap)
        
    #     # 第一阶段：轻度双边滤波（基础平滑）
    #     smoothed = cv2.bilateralFilter(heatmap_8bit, d=15, sigmaColor=50, sigmaSpace=50)
        
    #     # 第二阶段：自适应增强（仅边界区域）
    #     # 计算边界区域的梯度强度
    #     grad_x = cv2.Sobel(heatmap_8bit, cv2.CV_64F, 1, 0, ksize=3)
    #     grad_y = cv2.Sobel(heatmap_8bit, cv2.CV_64F, 0, 1, ksize=3)
    #     gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
        
    #     # 根据梯度强度调整平滑强度
    #     strong_edges = gradient_magnitude > 50  # 强边界
    #     medium_edges = gradient_magnitude > 25  # 中等边界
        
    #     # 对强边界应用更强的平滑
    #     strong_mask = np.logical_and(border_mask, strong_edges)
    #     if np.any(strong_mask):
    #         strong_smoothed = cv2.bilateralFilter(heatmap_8bit, d=25, sigmaColor=100, sigmaSpace=100)
    #         smoothed[strong_mask] = strong_smoothed[strong_mask]
        
    #     # 对中等边界应用中等平滑
    #     medium_mask = np.logical_and(border_mask, medium_edges)
    #     medium_mask = np.logical_and(medium_mask, ~strong_mask)  # 排除强边界
    #     if np.any(medium_mask):
    #         medium_smoothed = cv2.bilateralFilter(heatmap_8bit, d=20, sigmaColor=75, sigmaSpace=75)
    #         smoothed[medium_mask] = medium_smoothed[medium_mask]
        
    #     # 将结果转换回浮点型并归一化
    #     return smoothed.astype(np.float32) / 255.0
    
    # # 3. 应用专业级边界处理
    # border_mask = create_precise_border_mask(full_heatmap.shape, grid, border_width=5)
    
    # # 检查是否有边界需要处理
    # if np.any(border_mask):
    #     full_heatmap = adaptive_smoothing(full_heatmap, border_mask)
    
    return full_heatmap

# 验证函数（集成Grad-CAM）
def val_with_gradcam(checkpoint, cfg):
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    
    # 创建模型
    model = create_model(cfg)
    checkpoint_data = torch.load(checkpoint, map_location='cpu')
    local_rank = int(os.environ["LOCAL_RANK"])
    
    # 分布式设置
    model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    model = model.cuda()
    model = torch.nn.parallel.DistributedDataParallel(
        model, device_ids=[local_rank], broadcast_buffers=False, output_device=local_rank, find_unused_parameters=True
    )
    
    # 加载模型权重
    model.load_state_dict(checkpoint_data['model'])
    model.eval()
    
    # 创建验证集
    valset = SemiDataset(
        name=cfg['dataset'],
        root=cfg['data_root'],
        mode='val'
    )
    
    # 分布式采样器
    valsampler = torch.utils.data.distributed.DistributedSampler(valset, num_replicas=world_size, rank=rank)
    valloader = DataLoader(valset, batch_size=1, shuffle=False, num_workers=4, sampler=valsampler)
    
    # 创建保存结果的文件夹
    output_dir = os.path.join(cfg['save_path'], 'gradcam_results')
    os.makedirs(output_dir, exist_ok=True)
    
    # 自动查找最后一个卷积层
    last_conv_layer = None
    last_conv_name = None
    for name, module in model.module.named_modules():
        if isinstance(module, torch.nn.Conv2d):
            print(f"找到卷积层: {name}")
            last_conv_layer = module
            last_conv_name = name
    
    if last_conv_layer is None:
        raise ValueError("无法在模型中找到卷积层")
    else:
        print(f"使用最后一个卷积层: {last_conv_name} 作为目标层")
        target_layer = last_conv_layer
    
    gradcam = GradCAM(model, target_layer)
    visualizer = GradCAMVisualizer()
    
    # 类别名称（根据您的数据集定义）
    class_names = [
        'Matrix', 'Austenite', 'Martensite_Austenite', 'Precipitate', 'Defect'
    ]
    
    # 运行标准评估以获取概率
    eval_mode = 'sliding_window' #if cfg['dataset'] == 'dam' else 'original'
    mIoU, iou_class, imgs, masks, preds,prob = evaluate(model, valloader, eval_mode, cfg, multiplier=14)
    
    # 处理每个图像
    for i, batch in enumerate(tqdm(valloader, desc="处理图像")):
        img, mask, img_id = batch
        img = img.cuda()
        
        # 获取原始图像（未预处理）
        original_img = valset.get_original_image(i)  # 假设数据集有这个方法
        
        # 前向传播获取输出
        with torch.no_grad():
            # output = model(img)
            # probabilities = torch.softmax(output, dim=1).squeeze(0)
            probabilities = prob
        
        # 只在主进程保存结果
        if rank == 0:
            # 保存原始图像
            img_path = os.path.join(output_dir, f"{i}_original.png")
            simple_save_image(original_img, img_path)
            
            # 为每个非背景类别生成热力图
            for class_idx in range(cfg['nclass']):  # 跳过背景类别
                class_name = class_names[class_idx]
                
                # 检查类别概率是否足够高
                class_prob = torch.mean(probabilities[class_idx]).item()
                if class_prob < 0.05:  # 概率阈值
                    continue
                
                # 使用滑动窗口策略生成热力图
                full_heatmap = generate_sliding_window_gradcam(
                    model=model,
                    gradcam=gradcam,
                    original_img=original_img,
                    class_idx=class_idx,
                    crop_size=cfg['crop_size'],
                    multiplier=1
                )
                
                # 可视化并保存
                output_path = os.path.join(output_dir, f"{i}_gradcam_{class_idx}_{class_name}.png")
                visualizer.visualize(full_heatmap, original_img, class_name, output_path)
    
    # 打印结果
    if rank == 0:
        print('Mean IoU: {:.2f}'.format(mIoU))
        for cls_idx, iou in enumerate(iou_class):
            print('Class {} IoU: {:.2f}'.format(cls_idx, iou))

# 调用函数
if __name__ == '__main__':
    # 初始化分布式环境
    dist.init_process_group(backend='nccl')
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    
    checkpoint = 'exp/dam/unimatch_v2/dinov2_large/42/20250725_0.95/best.pth'
    cfg = {
        'dataset': 'dam',
        'data_root': 'dataset/dam',
        'save_path': 'hotgraph/MetalDAM_0.95_nosmooth',
        'nclass': 5,
        'crop_size': 350,
        'backbone': 'dinov2_large'
    }
    
    val_with_gradcam(checkpoint, cfg)