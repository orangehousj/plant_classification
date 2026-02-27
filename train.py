import torch  # PyTorch深度学习框架
import torchvision.transforms as transforms  # 图像预处理工具
import torch.optim as optim  # 优化器模块
import torch.nn as nn  # 神经网络模块
from torch.utils.data import Dataset, DataLoader  # 数据集加载工具

import argparse  # 命令行参数解析
import matplotlib.pyplot as plt  # 绘图库
import os  # 操作系统接口
import json  # JSON文件处理
from PIL import Image  # 图像处理库
import warnings
warnings.filterwarnings("ignore", category=UserWarning)
import sys

sys.path.append('/root/project1')

# 获取模型
from project2.plant_classification.helper.models import get_model # 自定义模型加载函数


# 自定义数据集类（核心组件：数据加载）
class ImageFolderDataset(Dataset):
    def __init__(self, root, label_file, transform=None):
        """
        初始化数据集类（关键步骤：数据路径处理和数据转换设置）
        - root: 图像存储根目录
        - label_file: 包含图像标签的JSON文件路径
        - transform: 图像预处理流水线
        """
        self.root = root
        self.transform = transform
        self.data_paths = []  # 存储图像路径
        self.labels = []      # 存储对应标签

        # 读取标签文件（关键步骤：数据标注加载）
        with open(label_file, 'r') as f:
            lines = f.readlines()
            for line in lines:
                image_name, label = line.strip("\n").split('\t')
                image_path = os.path.join(self.root, image_name)
                self.data_paths.append(image_path)
                self.labels.append(int(label)) 

    def __len__(self):
        """返回数据集样本数量（必要方法）"""
        return len(self.data_paths)

    def __getitem__(self, idx):
        """获取单个样本（核心方法：数据加载和预处理）"""
        image_path = self.data_paths[idx]
        label = self.labels[idx]
        image = Image.open(image_path).convert('RGB')  # 加载图像并转为RGB
        
        # 应用数据增强/预处理（关键步骤：图像变换）
        if self.transform:
            image = self.transform(image)
        return image, label


# 数据准备组件（核心组件：数据预处理和加载器创建）
def get_dataset_plant(args):
    # 训练集数据增强策略
    train_transform = transforms.Compose([
        # 1. 缩放控制（指定尺寸，替代原随机裁剪的尺寸固定需求）
        transforms.Resize((256, 256)),  # 先统一缩放到256x256，为后续裁剪留空间
        # 2. 随机裁剪缩放（保留原有功能，裁剪到目标尺寸224x224）
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),  # scale控制裁剪区域占比（0.8-1.0）
        # 3. 随机翻转（包含水平+垂直，即上下左右翻转）
        transforms.RandomHorizontalFlip(p=0.5),  # 随机水平翻转（左右），概率0.5
        transforms.RandomVerticalFlip(p=0.5),    # 随机垂直翻转（上下），概率0.5
        # 4. 随机颜色增强（亮度=光照，对比度）
        transforms.ColorJitter(
            brightness=(0.5, 1.5),  # 随机光照增强：亮度范围0.5-1.5（<1变暗，>1变亮）
            contrast=(0.5, 1.5)     # 随机对比度增强：对比度范围0.5-1.5
        ),
        # 5. 转为张量+标准化（保留原有功能）
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])
    

    # 验证集预处理（关键区别：无数据增强，仅做中心裁剪）
    val_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    # 创建数据集实例（核心对象：训练/测试数据容器）
    train_dataset = ImageFolderDataset(
        root=args.base_path,
        label_file=args.label_file_train,
        transform=train_transform
    )
    val_dataset = ImageFolderDataset(
        root=args.base_path,
        label_file=args.label_file_val,
        transform=val_transform
    )
    test_dataset = ImageFolderDataset(
        root=args.base_path,
        label_file=args.label_file_val,
        transform=val_transform
    )
    # 创建数据加载器（关键组件：批量数据生成器）
    train_loader = DataLoader(
        train_dataset,
        shuffle=True,         # 训练时打乱数据
        batch_size=args.batch_size,
        num_workers=4         # 多进程加速（实际使用时根据硬件调整）
    )

    val_loader = DataLoader(
        val_dataset,
        shuffle=False,        # 测试时不需打乱
        batch_size=args.batch_size
    )
    test_loader = DataLoader(
        test_dataset,
        shuffle=False,        # 测试时不需打乱
        batch_size=args.batch_size
    )
    return train_loader, val_loader, test_loader


# 模型训练组件（核心组件：前向传播+反向传播）
def train(model, train_loader, criterion, optimizer, epoch, device):
    """
    训练单epoch流程（关键步骤：模型参数更新）
    - model: 待训练模型
    - train_loader: 训练数据加载器
    - criterion: 损失函数
    - optimizer: 优化器
    - epoch: 当前训练轮次
    - device: 计算设备（CPU/GPU）
    """
    model.train()  # 切换训练模式（启用Dropout等）
    running_loss = 0.0
    correct = 0
    total = 0

    # 迭代训练批次数据（核心循环）
    for i, (inputs, labels) in enumerate(train_loader):
        # import pdb;pdb.set_trace()
        inputs, labels = inputs.to(device), labels.to(device)  # 数据迁移到设备

        optimizer.zero_grad()  # 梯度清零（关键步骤：防止梯度累积）
        
        # 前向传播
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        
        # 反向传播（核心计算：梯度计算）
        loss.backward()
        optimizer.step()  # 参数更新

        # 统计指标
        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    # 计算epoch指标
    train_loss = running_loss / len(train_loader)
    train_acc = correct / total
    print(f'Epoch {epoch+1}: Train Loss: {train_loss:.3f}, Accuracy: {train_acc*100:.2f}%')
    return train_loss, train_acc


# 模型验证组件（核心功能：模型性能评估）
def test(model, test_loader, criterion, device):
    """模型测试流程（关键区别：无梯度计算）"""
    model.eval()  # 切换评估模式（关闭Dropout等）
    correct = 0
    total = 0
    running_loss = 0.0

    with torch.no_grad(): 
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            
            # 前向传播
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            # 统计指标
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    test_loss = running_loss / len(test_loader)
    test_acc = correct / total
    print(f'Test Loss: {test_loss:.3f}, Accuracy: {test_acc*100:.2f}%')
    return test_loss, test_acc


# 主流程组件（核心组件：训练流程编排）
def main(args):
    # 设备选择（关键配置：GPU加速）
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f'Using device: {device}')

    # 获取数据（关键步骤：数据准备）
    train_loader, valtest_loader, test_loader = get_dataset_plant(args)

    # 模型初始化（核心组件：模型架构选择）
    model = get_model(
        model_name=args.model_name,
        num_classes=args.num_classes,
        pretrained=args.load_pretrained  # 使用预训练权重（迁移学习关键）
    ).to(device)

    # 损失函数和优化器（核心组件：学习目标定义和优化策略）
    criterion = nn.CrossEntropyLoss()  # 分类任务常用损失函数
    optimizer = optim.SGD(  # 随机梯度下降优化器
        model.parameters(),
        lr=args.learning_rate,
        momentum=0.9  # 可添加动量参数（常见优化技巧）
    )

    # 训练指标记录（可视化准备）
    train_losses, train_accuracies = [], []
    val_losses, val_accuracies = [], []
    # ====================== 早停参数（3个核心参数） ======================
    best_val_acc = 0.0          # 记录最佳验证准确率
    patience = 50               # 容忍30个epoch无提升
    no_improve_count = 0        # 连续无提升的计数器
    save_path = "best_model.pth"  # 最佳模型保存路径（可自定义）
    
    # 训练循环（核心流程：迭代优化）
    for epoch in range(args.epochs):
        # 单个epoch训练
        train_loss, train_acc = train(
            model, train_loader, criterion,
            optimizer, epoch, device
        )
        
        # 模型验证
        val_loss, val_acc = test(
            model, valtest_loader, criterion, device
        )
        
        # 记录指标
        train_losses.append(train_loss)
        train_accuracies.append(train_acc)
        val_losses.append(val_loss)
        val_accuracies.append(val_acc)

        # ====================== 早停逻辑 ======================
        # 1. 判断验证准确率是否提升
        if val_acc > best_val_acc:
            best_val_acc = val_acc  # 更新最佳准确率
            no_improve_count = 0    # 重置计数器
            best_model_state = model.state_dict()  # 保存最佳模型参数
            torch.save(best_model_state, save_path)
        else:
            no_improve_count += 1   # 无提升，计数器+1
            print(f"无提升次数: {no_improve_count}/{patience}")
        
        # 2. 触发早停：连续无提升次数达到patience
        if no_improve_count >= patience:
            print(f"早停触发！在epoch {epoch+1} 停止训练（最佳准确率：{best_val_acc:.4f}）")
            # model.load_state_dict(best_model_state)  # 加载最佳模型
            checkpoint = torch.load(save_path)
            model.load_state_dict(checkpoint)
            
            break  # 终止训练循环

    # 可视化训练过程（关键分析工具）
    plt.figure(figsize=(10, 5))
    # 损失曲线
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='Train')
    plt.plot(val_losses, label='Test')
    plt.title('Loss Curve')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    # 准确率曲线
    plt.subplot(1, 2, 2)
    plt.plot(train_accuracies, label='Train')
    plt.plot(val_accuracies, label='Test')
    plt.title('Accuracy Curve')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    # 保存结果
    plt.savefig(f'training_plot_{args.save_fig_name}.png')
    plt.close()  # 防止内存泄漏

    # 模型验证
    test_loss, test_acc = test(
        model, test_loader, criterion, device
    )
    print("test_loss:", test_loss, "test_acc:", test_acc)

# 参数配置组件（核心功能：实验配置管理）
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="图像分类训练脚本")
    
    # 数据参数
    parser.add_argument("--base_path", type=str, default="/root/project1/project2/plant_classification/dataset/images",
                        help="图像数据根目录")
    parser.add_argument("--label_file_train", type=str,
                        default="/root/project1/project2/plant_classification/dataset/label_file/train.txt",
                        help="训练集标签文件路径")
    parser.add_argument("--label_file_val", type=str,
                        default="/root/project1/project2/plant_classification/dataset/label_file/val.txt",
                        help="验证集标签文件路径")
    parser.add_argument("--label_file_test", type=str,
                        default="/root/project1/project2/plant_classification/dataset/label_file/test.txt",
                        help="验证集标签文件路径")
    # 模型参数
    parser.add_argument("--model_name", type=str, default="custom",
                        help="可选: custom, resnet18, resnet34")
    parser.add_argument("--load_pretrained", action="store_true",
                    help="是否加载预训练权重，迁移学习的关键）")

    parser.add_argument("--num_classes", type=int, default=4,
                        help="分类类别数")
    
    # 训练参数
    parser.add_argument("--batch_size", type=int, default=32,
                        help="训练批次大小（根据GPU显存调整）")
    parser.add_argument("--learning_rate", type=float, default=0.001,
                        help="初始学习率（重要超参数）")
    parser.add_argument("--epochs", type=int, default=300,
                        help="训练总轮次")
    
    # 实验管理
    parser.add_argument("--save_fig_name", type=str, default="exp2",
                        help="结果图表保存名称（方便实验对比）")
    
    args = parser.parse_args()
    
    # 启动训练流程
    main(args)
