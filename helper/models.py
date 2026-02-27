import torch.nn as nn
import torch.nn.functional as F
import torchvision
import sys
import os
sys.path.append('/root/project1')

# 使用自己写的resnet18，从helper包下的resnet模块导入resnet18函数
from project2.plant_classification.helper.resnet import resnet18


class ResidualBlock(nn.Module):
    """
    残差块类，用于构建网络中的残差连接块。残差连接可以帮助缓解梯度消失问题，使得网络更容易训练。

    参数:
        in_channels (int): 输入通道数，即输入特征图的通道数量。
    """
    def __init__(self, in_channels):
        """
        初始化ResidualBlock类。

        参数:
            in_channels (int): 输入通道数，该值将决定卷积层的输入和输出通道数。
        """
        # 调用父类nn.Module的构造函数
        super(ResidualBlock,self).__init__()
        # 定义第一个卷积层，输入通道数和输出通道数都为in_channels，卷积核大小为3，填充为1以保持特征图尺寸不变
        self.conv1 = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1)
        # 定义第二个卷积层，输入通道数和输出通道数都为in_channels，卷积核大小为3，填充为1以保持特征图尺寸不变
        self.conv2 = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1)

    def forward(self, x):
        """
        前向传播函数，定义了残差块的计算流程。

        参数:
            x (tensor): 输入张量，即输入到残差块的特征图。

        返回:
            tensor: 输出张量，经过残差块处理后的特征图。
        """
        # 保存输入作为残差，用于后续的残差连接
        residual = x
        # 第一个卷积层，然后使用ReLU激活函数
        out = F.relu(self.conv1(x))
        # 第二个卷积层
        out = self.conv2(out)
        # 残差连接，将卷积后的结果与原始输入相加
        out +=residual
        # 最后再使用ReLU激活函数
        out = F.relu(out)
        return out
    
class Net(nn.Module):
    """
    网络类，用于定义一个自定义的神经网络结构。该网络包含卷积层、残差块、池化层和全连接层。

    """
    def __init__(self, num_classes=10):
        """
        初始化Net类。

        参数:
            num_classes (int): 分类任务的类别数量，默认为10。
        """
        # 调用父类nn.Module的构造函数
        super(Net,self).__init__()
        # 第一个卷积层，输入通道数为3（通常对应RGB图像），输出通道数为16，卷积核大小为5
        self.conv1 = nn.Conv2d(3,16,kernel_size=5)
        # 第二个卷积层，输入通道数为16，输出通道数为32，卷积核大小为5
        self.conv2 = nn.Conv2d(16,32,kernel_size=5)
        # 第一个残差块，输入通道数为16
        self.rblock1 = ResidualBlock(16)
        # 第二个残差块，输入通道数为32
        self.rblock2 = ResidualBlock(32)
        # 最大池化层，池化核大小为2，用于下采样特征图
        self.mp = nn.MaxPool2d(2)
        # 全连接层，输入特征数需要根据前面层的输出计算，这里暂时设为89888，输出特征数为分类任务的类别数量
        self.fc = nn.Linear(89888, num_classes)

    def forward(self, x):
        """
        前向传播函数，定义了整个网络的计算流程。

        参数:
            x (tensor): 输入张量，通常是图像数据。

        返回:
            tensor: 输出张量，经过网络处理后的分类得分。
        """
        # 获取输入的批量大小
        in_size = x.size(0)
        # 第一个卷积层，然后使用ReLU激活函数，再进行最大池化
        x = self.mp(F.relu(self.conv1(x)))
        # 通过第一个残差块
        x = self.rblock1(x)
        # 第二个卷积层，然后使用ReLU激活函数，再进行最大池化
        x = self.mp(F.relu(self.conv2(x)))
        #通过第二个残差块
        x = self.rblock2(x)
        # 将特征图展平为一维向量，以便输入到全连接层
        x = x.view(in_size,-1)
         # 可在此处添加调试断点，用于检查中间结果
        # import pdb;pdb.set_trace()
        # 通过全连接层得到分类得分
        x = self.fc(x)
        return x
    
def get_model(model_name=None, num_classes=10, pretrained=True):
    """
    获取指定模型的实例。根据传入的模型名称，创建相应的模型，并根据需要加载预训练权重。

    参数:
        model_name (str): 模型名称，可选值为"custom"、"resnet18"、"resnet34"。
        num_classes (int): 类别数量，用于设置模型最后一层的输出维度。
        pretrained (bool): 是否加载预训练模型，默认为True。

    返回:
        torch.nn.Module: 模型实例，可用于后续的训练或推理。
    """
    # 打印当前选择的模型名称
    print('==> model name {}'.format(model_name))
    if model_name == "custom":
        # 如果选择自定义模型，创建Net类的实例
        model = Net(num_classes=num_classes)
    elif model_name == "resnet18" : # 使用自己写的resnet18
         # 调用自定义的resnet18函数创建模型，并根据pretrained参数决定是否加载预训练权重
        # model = resnet18(pretrained=pretrained)
        # 调用torchvision.models中的resnet18函数创建模型，并根据pretrained参数决定是否加载预训练权重
        model = torchvision.models.resnet18(pretrained=pretrained)
        # 获取原模型最后一层（全连接层）的输入特征数
        num_ftrs = model.fc.in_features
        # 将原模型的最后一层替换为新的全连接层，输出维度为num_classes
        model.fc = nn.Linear(num_ftrs, num_classes)
    elif model_name == "resnet34":  # 使用torch库里面写好的resnet34
        # 调用torchvision.models中的resnet34函数创建模型，并根据pretrained参数决定是否加载预训练权重
        model = torchvision.models.resnet34(pretrained=pretrained)
        # 获取原模型最后一层（全连接层）的输入特征数
        num_ftrs = model.fc.in_features
        # 将原模型的最后一层替换为新的全连接层，输出维度为num_classes
        model.fc = nn.Linear(num_ftrs,num_classes)

    else:
        # 如果传入的模型名称不在支持范围内，抛出值错误异常
        raise ValueError("Unknown model value of : {}".format(model_name))
    return model








