import torch
import os
from torch.utils.data import DataLoader
from dataset.semi import SemiDataset
from model.semseg.dpt import DPT
from supervised import evaluate  # 假设你有一个 evaluate 函数来计算指标
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from PIL import Image
import torch.distributed as dist
def create_model(cfg):
    model_configs = {
        'small': {'encoder_size': 'small', 'features': 64, 'out_channels': [48, 96, 192, 384]},
        'base': {'encoder_size': 'base', 'features': 128, 'out_channels': [96, 192, 384, 768]},
        'large': {'encoder_size': 'large', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
        'giant': {'encoder_size': 'giant', 'features': 384, 'out_channels': [1536, 1536, 1536, 1536]}
    }
    
    model = DPT(**{**model_configs[cfg['backbone'].split('_')[-1]], 'nclass': cfg['nclass']})
    return model

def save_image(image, path):
    # 将图像保存为文件
    img = Image.fromarray((image * 255).astype(np.uint8))  # 假设图像在 [0, 1] 范围内
    img.save(path)
def simple_save_image(tensor, path):
    # """最简单的图像保存函数"""
    Image.fromarray(tensor.astype(np.uint8)).save(path)
    
def apply_colormap(mask):
    # 创建一个空的 RGB 图像
    color_mask = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)
    
    # 定义颜色映射表，假设有5个类别
    color_map = {
        0: [54, 1, 84],       
        1: [49, 102, 141],      
        2: [248, 230, 33],     
        3: [255, 99, 71]
    }
    
    # 将类别映射到颜色
    for class_id, color in color_map.items():
        color_mask[mask == class_id] = color
    
    return color_mask

def val(checkpoint, cfg):
    rank = torch.distributed.get_rank()
    world_size = torch.distributed.get_world_size()
    # 创建模型实例
    model = create_model(cfg)
    # 加载检查点
    checkpoint = torch.load(checkpoint,map_location='cpu')
    local_rank = int(os.environ["LOCAL_RANK"])
    
    model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    model = model.cuda()
    model = torch.nn.parallel.DistributedDataParallel(
        model, device_ids=[local_rank], broadcast_buffers=False, output_device=local_rank, find_unused_parameters=True
    )
    # 设置分布式环境
    # 加载模型权重
    model.load_state_dict(checkpoint['model'])
    model.eval()  # 设置为评估模式
    
    # 创建验证集
    valset = SemiDataset(
        name=cfg['dataset'],
        root=cfg['data_root'],
        mode='val'
    )
    
     # 使用 DistributedSampler
    valsampler = torch.utils.data.distributed.DistributedSampler(valset, num_replicas=world_size, rank=rank)
    valloader = DataLoader(valset, batch_size=1, shuffle=False, num_workers=4, sampler=valsampler)
    # 创建保存结果的文件夹
    output_dir = os.path.join(cfg['save_path'], 'val_results')
    os.makedirs(output_dir, exist_ok=True)

    eval_mode = 'sliding_window' if cfg['dataset'] == 'UHCS' else 'original'
    mIoU, iou_class, imgs, masks, preds = evaluate(model, valloader, eval_mode, cfg, multiplier=14)
     # 只在主进程中保存结果
    if rank == 0:
        for i in range(len(imgs)):
            # print(imgs[0].shape)
            # print(imgs[0])
            # print(masks[0].shape)
            # print(masks[0])
            # print(preds[0].shape)
            # print(preds[0])
            # # 保存图像、掩码和预测结果
            # save_image(imgs[0].squeeze(0).cpu().numpy(), os.path.join(output_dir, f'img_{i}.png'))  # 保存原始图像
    
            # 将掩码转换为 RGB 图像并保存
            color_mask = apply_colormap(masks[i].squeeze(0).cpu().numpy())  # 使用颜色映射表
            mask_dir = os.path.join(output_dir, 'mask')
            os.makedirs(mask_dir, exist_ok=True)
            simple_save_image(color_mask, os.path.join(mask_dir,f'mask_{i}.png'))  # 保存为 RGB 图像
    
            # 保存预测结果（假设 preds 是类别索引）
            pred_color = apply_colormap(preds[i].squeeze(0).cpu().numpy())  # 使用颜色映射表
            pred_dir = os.path.join(output_dir, 'pred')
            os.makedirs(pred_dir, exist_ok=True)
            simple_save_image(pred_color, os.path.join(pred_dir,f'pred_{i}.png'))  # 保存为 RGB 图像


    # 打印结果
    print('Mean IoU: {:.2f}'.format(mIoU))
    for cls_idx, iou in enumerate(iou_class):
        print('Class {} IoU: {:.2f}'.format(cls_idx, iou))

# 调用 val 函数
if __name__ == '__main__':
    # 初始化分布式环境
    dist.init_process_group(backend='nccl')  # 或者使用 'gloo'，根据您的环境选择
    local_rank = int(os.environ["LOCAL_RANK"])  # 获取当前进程的 rank
    torch.cuda.set_device(local_rank)  # 设置当前进程使用的 GPU
    checkpoint = 'exp/UHCS/unimatch_v2-Copy1/dinov2_large/24/20250728_batch2_10_1.25/latest.pth'  # 替换为你的模型路径
    cfg = {
        'dataset': 'UHCS',  # 替换为你的数据集名称
        'data_root': 'dataset/UHCS',  # 替换为你的数据根目录
        'save_path': 'unimatch_v2-Copy1/dinov2_large/24/20250728_batch2_10_1.25',  # 替换为保存结果的路径
        'nclass': 4,
        'crop_size': 350,
        'backbone': 'dinov2_large'
    }
    val(checkpoint, cfg)