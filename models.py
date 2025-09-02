import math

import torch.nn as nn
from torchvision import models
import torch
import torch.nn.functional as F


def get_model(name="vgg16", use_cuda=True, num_dataclasses=10):
    global model
    if name == "ResNet18ClientNetwork":
        model = ResNet18ClientNetwork()
    elif name=="ResNet18ServerNetwork":
        #model=ResNet18ServerNetwork_test(Baseblock,[2,2,2],num_dataclasses)
        model = ResNet18ServerNetwork(num_dataclasses=num_dataclasses)
    elif name == "ResNet18Complete":
        model = ResNet18Complete(num_dataclasses=num_dataclasses)
    elif name == "ResNet18Complete_MOON":
        model = ResNet18Complete_MOON(num_dataclasses=num_dataclasses)
    elif name == "LeNet_MOON":
        model = LeNet_MOON(num_dataclasses=num_dataclasses)
    elif name == "ResNet34ClientNetwork":
        model = ResNet34ClientNetwork()
    elif name == "ResNet34ServerNetwork":
        model = ResNet34ServerNetwork(Baseblock, [3, 4, 6, 3], num_dataclasses)
    elif name == "LeNetClientNetwork":
        model = LeNetClientNetwork()
    elif name == "LeNetServerNetwork":
        model = LeNetServerNetwork()
    elif name == "GeneratorNetwork":
        model = GeneratorNetwork()
    elif name == "LeNetComplete":
        model = LeNetComplete()
    elif name == "AlexNetClientNetwork":
        model = AlexNetClientNetwork()
    elif name == "AlexNetServerNetwork":
        model = AlexNetServerNetwork()
    elif name == "ResNet18_PFSL_front":
        model = ResNet18_PFSL_front(pretrained=False)
    elif name == "ResNet18_PFSL_center":
        model = ResNet18_PFSL_center(pretrained=False)
    elif name == "ResNet18_PFSL_back":
        model = ResNet18_PFSL_back(pretrained=False,num_dataclasses=num_dataclasses)
    elif name == "LeNet_PFSL_front":
        model = LeNet_PFSL_front()
    elif name == "LeNet_PFSL_center":
        model = LeNet_PFSL_center()
    elif name == "LeNet_PFSL_back":
        model = LeNet_PFSL_back(num_dataclasses=num_dataclasses)

    if torch.cuda.is_available() and use_cuda:
        return model.to('cuda')
    else:
        return model


class LeNetComplete(nn.Module):
    """CNN based on the classical LeNet architecture, but with ReLU instead of
    tanh activation functions and max pooling instead of subsampling."""
    def __init__(self):
        super(LeNetComplete, self).__init__()
        # First block - convolutional
        self.block1 = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=6, kernel_size=5),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2))
        # Second block - convolutional
        self.block2 = nn.Sequential(
            nn.Conv2d(in_channels=6, out_channels=16, kernel_size=5),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2))
        # Third block - fully connected
        self.block3 = nn.Sequential(
            nn.Linear(in_features=256, out_features=120),
            nn.ReLU(),
            nn.Linear(in_features=120, out_features=84),
            nn.ReLU(),
            nn.Linear(in_features=84, out_features=10))

    def forward(self, x):
        """Define forward pass of CNN
        Args:
            x: Input Tensor
        Returns:
          x: Output Tensor
        """
        # Apply first convolutional block to input tensor
        x = x.cuda()
        x = self.block1(x)
        # Apply second convolutional block to input tensor
        x = self.block2(x)
        # Flatten outputss
        x = x.view(-1, 4*4*16)
        # Apply first fully-connected block to input tensor
        x = self.block3(x)
        return F.log_softmax(x, dim=1)

class GeneratorNetwork(nn.Module):
    """only use for MNIST."""
    def __init__(self):
        super(GeneratorNetwork, self).__init__()

        # First block - convolutional
        self.block1 = nn.Sequential(
            nn.Linear(784, 256),
            # 该函数相比于ReLU，保留了一些负轴的值，缓解了激活值过小而导致神经元参数无法更新的问题，其中α\alphaα默认0.01。
            nn.LeakyReLU(0.2),
            nn.Linear(256, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 1),
            # 将值映射到0~1
            nn.Sigmoid()
            )

    def forward(self, x):
        """Defines forward pass of CNN until the split layer, which is the first
        convolutional layer

        Args:
            x: Input Tensor

        Returns:
          x: Output Tensor
        """
        # Apply first convolutional block to input tensor
        x = x.cuda()
        x = self.block1(x)

        return x


class LeNetClientNetwork(nn.Module):
    """CNN following the architecture of:
    https://medium.com/ml2vec/intro-to-pytorch-with-image-classification-on-a- \
            fashion-clothes-dataset-e589682df0c5

    The ClientNetwork is used for Split Learning and implements the CNN
    until the first convolutional layer."""
    def __init__(self):
        super(LeNetClientNetwork, self).__init__()

        # First block - convolutional
        self.block1 = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=6, kernel_size=5),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2))

    def forward(self, x):
        """Defines forward pass of CNN until the split layer, which is the first
        convolutional layer

        Args:
            x: Input Tensor

        Returns:
          x: Output Tensor
        """
        # Apply first convolutional block to input tensor
        x = x.cuda()
        x = self.block1(x)

        return x


class LeNetServerNetwork(nn.Module):
    """CNN following the architecture of:
    https://medium.com/ml2vec/intro-to-pytorch-with-image-classification-on-a- \
            fashion-clothes-dataset-e589682df0c5

    The ServerNetwork is used for Split Learning and implements the CNN
    from the split layer until the last."""
    def __init__(self):
        super(LeNetServerNetwork, self).__init__()

        # Second block - convolutional
        self.block2 = nn.Sequential(
            nn.Conv2d(in_channels=6, out_channels=16, kernel_size=5),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2))

        # Third block - fully connected
        self.block3 = nn.Sequential(
            nn.Linear(in_features=256, out_features=120),
            nn.ReLU(),
            nn.Linear(in_features=120, out_features=84),
            nn.ReLU(),
            nn.Linear(in_features=84, out_features=10))

    def forward(self, x):
        """Defines forward pass of CNN from the split layer until the last

        Args:
            x: Input Tensor

        Returns:
          x: Output Tensor
        """
        # Apply second convolutional block to input tensor
        x = self.block2(x)

        # Flatten output
        #x = x.view(-1, 4*4*16)
        x = x.view(x.size(0), -1)

        # Apply fully-connected block to input tensor
        x = self.block3(x)

        return x


class ResNet18ClientNetwork_test(nn.Module):
    def __init__(self):
        super(ResNet18ClientNetwork_test, self).__init__()
        self.layer1 = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )
        self.layer2 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
        )

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

    def forward(self, x):
        x = x.cuda()
        resudial1 = F.relu(self.layer1(x))
        out1 = self.layer2(resudial1)
        out1 = out1 + resudial1  # adding the resudial inputs -- downsampling not required in this layer
        resudial2 = F.relu(out1)
        return resudial2


class ResNet18ClientNetwork(nn.Module):
    def __init__(self, input_channels=3, pretrained=False):
        super(ResNet18ClientNetwork, self).__init__()
        model = models.resnet18(pretrained=pretrained)
        model_children = list(model.children())

        self.input_channels = input_channels
        if self.input_channels == 1:
            self.conv_channel_change = nn.Conv2d(1, 3, kernel_size=3, stride=1, padding=1, bias=False)

        self.front_model = nn.Sequential(*model_children[:4])

        if pretrained:
            for param in self.front_model.parameters():
                param.requires_grad = False

    def forward(self, x):
        if next(self.parameters()).is_cuda:
            x = x.cuda()
        if self.input_channels == 1:
            x = self.conv_channel_change(x)
        x = self.front_model(x)
        return x

class ResNet18_PFSL_front(nn.Module):
    def __init__(self, input_channels=3, pretrained=False):
        super(ResNet18_PFSL_front, self).__init__()
        model = models.resnet18(pretrained=pretrained)
        model_children = list(model.children())
        self.input_channels = input_channels
        if self.input_channels == 1:
            self.conv_channel_change = nn.Conv2d(1, 3, 3, 1, 2)  # to keep the image size same as input image size to this conv layer
        self.front_model = nn.Sequential(*model_children[:4])

        if pretrained:
            layer_iterator = iter(self.front_model)
            for i in range(4 - 0):
                layer = layer_iterator.__next__()
                for param in layer.parameters():
                    param.requires_grad = False

    def forward(self, x):
        x = x.cuda()
        if self.input_channels == 1:
            x = self.conv_channel_change(x)
        x = self.front_model(x)
        return x


class ResNet18_PFSL_center_test(nn.Module):
    def __init__(self, pretrained=False):
        super(ResNet18_PFSL_center_test, self).__init__()
        model = models.resnet18(pretrained=pretrained)
        model_children = list(model.children())
        global center_model_length
        center_model_length = len(model_children) - 4 - 3
        self.center_model = nn.Sequential(*model_children[4:center_model_length + 4])
        if pretrained:
            layer_iterator = iter(self.center_model)
            for i in range(center_model_length - 1):
                layer = layer_iterator.__next__()
                for param in layer.parameters():
                    param.requires_grad = False

    def freeze(self, epoch, pretrained=False):
        num_unfrozen_center_layers = 0
        if pretrained:
            layer_iterator = iter(self.center_model)
            for i in range(center_model_length - num_unfrozen_center_layers):
                layer = layer_iterator.__next__()
                for param in layer.parameters():
                    param.requires_grad = False

    def forward(self, x):
        x = self.center_model(x)
        return x


class ResNet18_PFSL_center(nn.Module):
    def __init__(self, pretrained=False):
        super(ResNet18_PFSL_center, self).__init__()
        model = models.resnet18(pretrained=pretrained)
        model_children = list(model.children())

        # 根据图示，Center Model 应该包含 layer1, layer2, layer3, 和 layer4。
        # 在 ResNet-18 的子模块列表中，它们对应索引 4, 5, 6, 7。
        # 因此，切片范围应为 [4:8]。
        self.center_model = nn.Sequential(*model_children[4:8])

        if pretrained:
            # 冻结前3个层 (layer1, layer2, layer3), 让 layer4 可训练
            layers_to_freeze = list(self.center_model.children())[:3]
            for layer in layers_to_freeze:
                for param in layer.parameters():
                    param.requires_grad = False

    def forward(self, x):
        x = self.center_model(x)
        return x

class ResNet18_PFSL_back_test(nn.Module):
    def __init__(self, pretrained=False, output_dim=10):
        super(ResNet18_PFSL_back_test, self).__init__()
        model = models.resnet18(pretrained=pretrained)
        model_children = list(model.children())
        model_length = len(model_children)

        fc_layer = nn.Linear(512, output_dim)
        model_children = model_children[:-1] + [nn.Flatten()] + [fc_layer]
        self.back_model = nn.Sequential(*model_children[model_length-3:])

        if pretrained:
            layer_iterator = iter(self.back_model)
            for i in range(3-4):
                layer = layer_iterator.__next__()
                for param in layer.parameters():
                    param.requires_grad = False

    def forward(self, x):
        x = self.back_model(x)
        return x


class ResNet18_PFSL_back(nn.Module):
    def __init__(self, pretrained=False, num_dataclasses=10):
        super(ResNet18_PFSL_back, self).__init__()
        model = models.resnet18(pretrained=pretrained)
        model_children = list(model.children())

        # 根据图示，Back Model 只包含 avgpool 和 fc 层。
        # 在 ResNet-18 的子模块列表中，avgpool 是倒数第2个 (索引 -2)。
        self.back_model = nn.Sequential(
            model_children[-2],  # AdaptiveAvgPool2d
            nn.Flatten(),
            nn.Linear(512, num_dataclasses)  # 新的全连接层
        )
        # 预训练权重不影响此部分，因为我们使用的是新的全连接层。

    def forward(self, x):
        x = self.back_model(x)
        return x

class AlexNetClientNetwork(nn.Module):
    def __init__(self):
        super(AlexNetClientNetwork, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 192, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(192, 384, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(384, 256, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

    def forward(self, x):
        x = x.cuda()
        x = self.features(x)
        return x
class AlexNetServerNetwork(nn.Module):
    def __init__(self, class_num=10):
        super(AlexNetServerNetwork, self).__init__()

        # self.f2= nn.Sequential(

        # )
        self.classifier = nn.Sequential(
            nn.Dropout(),
            nn.Linear(256 * 4 * 4, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            nn.Linear(4096, class_num),
        )

    def forward(self, x):
        # x = self.f2(x)
        x = x.view(x.size(0), 256 * 4 * 4)
        x = self.classifier(x)
        return F.log_softmax(x, dim=1)


# Model at server side
# TODO:what's the function of the block
class Baseblock(nn.Module):
    expansion = 1

    def __init__(self, input_planes, planes, stride=1, dim_change=None):
        super(Baseblock, self).__init__()
        self.conv1 = nn.Conv2d(input_planes, planes, stride=stride, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, stride=1, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(planes)
        self.dim_change = dim_change

    def forward(self, x):
        res = x
        output = F.relu(self.bn1(self.conv1(x)))
        output = self.bn2(self.conv2(output))

        if self.dim_change is not None:
            res = self.dim_change(res)

        output += res
        output = F.relu(output)

        return output


class ResNet18ServerNetwork(nn.Module):
    def __init__(self, pretrained=False, num_dataclasses=10):
        """
        初始化服务端模型。
        该实现现在与原始的 (ResNet18_PFSL_center + ResNet18_PFSL_back) 在架构和冻结策略上完全等价。
        """
        super(ResNet18ServerNetwork, self).__init__()

        base_model = models.resnet18(pretrained=pretrained)
        model_children = list(base_model.children())

        # 1. 构建一个包含所有服务器端层的单一Sequential模型
        # 它包含了 layer1, layer2, layer3, layer4, avgpool, Flatten, 和最后的Linear层。
        # 切片 model_children[4:-1] 会得到 [layer1, layer2, layer3, layer4, avgpool]
        server_layers = list(model_children[4:-1])
        server_layers.extend([
            nn.Flatten(),
            nn.Linear(in_features=512, out_features=num_dataclasses)
        ])
        self.server_model = nn.Sequential(*server_layers)

        # 2. 实现与原始代码完全等价的参数冻结逻辑
        if pretrained:
            # ResNet-18 的Block在 self.server_model 中的索引是:
            # 0: layer1
            # 1: layer2
            # 2: layer3
            # 3: layer4

            # 原始代码冻结了 center 的前两个层 (layer1, layer2)
            layers_to_freeze = list(self.server_model.children())[:2]
            for layer in layers_to_freeze:
                for param in layer.parameters():
                    param.requires_grad = False

            # 原始代码没有冻结 back 部分 (即 layer4 及之后)，
            # 因此，这里的 layer3, layer4, aavgpool, flatten, linear 都是可训练的，
            # 这与原始逻辑完全一致。

    def forward(self, x):
        """前向传播直接通过单一的 self.server_model。"""
        return self.server_model(x)

class ResNet18ServerNetwork_test(nn.Module):
    def __init__(self, block, num_layers, num_dataclasses):
        super(ResNet18ServerNetwork_test, self).__init__()
        self.input_planes = 64
        self.layer3 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
        )

        self.layer4 = self._layer(block, 128, num_layers[0], stride=2)
        self.layer5 = self._layer(block, 256, num_layers[1], stride=2)
        self.layer6 = self._layer(block, 512, num_layers[2], stride=2)
        self.averagePool = nn.AvgPool2d(kernel_size=1, stride=1)
        self.fc = nn.Linear(512 * block.expansion, num_dataclasses)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

    def _layer(self, block, planes, num_layers, stride=2):
        dim_change = None
        if stride != 1 or planes != self.input_planes * block.expansion:
            dim_change = nn.Sequential(
                nn.Conv2d(self.input_planes, planes * block.expansion, kernel_size=1, stride=stride),
                nn.BatchNorm2d(planes * block.expansion))
        netLayers = []
        netLayers.append(block(self.input_planes, planes, stride=stride, dim_change=dim_change))
        self.input_planes = planes * block.expansion
        for i in range(1, num_layers):
            netLayers.append(block(self.input_planes, planes))
            self.input_planes = planes * block.expansion

        return nn.Sequential(*netLayers)

    def forward(self, x):
        out2 = self.layer3(x)
        out2 = out2 + x  # adding the resudial inputs -- downsampling not required in this layer
        x3 = F.relu(out2)

        x4 = self.layer4(x3)
        x5 = self.layer5(x4)
        x6 = self.layer6(x5)

        x7 = F.avg_pool2d(x6, 1)
        x8 = x7.view(x7.size(0), -1)
        y_hat = self.fc(x8)

        return y_hat


class ResNet34ClientNetwork(nn.Module):
    def __init__(self):
        super(ResNet34ClientNetwork, self).__init__()
        self.layer1 = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )
        self.layer2 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
        )

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

    def forward(self, x):
        x = x.cuda()
        resudial1 = F.relu(self.layer1(x))
        out1 = self.layer2(resudial1)
        out1 = out1 + resudial1  # adding the residual inputs -- downsampling not required in this layer
        resudial2 = F.relu(out1)
        return resudial2
class ResNet34ServerNetwork(nn.Module):
    def __init__(self, block, num_layers, num_dataclasses):
        super(ResNet34ServerNetwork, self).__init__()
        self.input_planes = 64
        self.layer3 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
        )

        # ResNet34 has more layers, so we need to adjust the number of blocks in each layer
        self.layer4 = self._layer(block, 128, num_layers[0], stride=2)
        self.layer5 = self._layer(block, 256, num_layers[1], stride=2)
        self.layer6 = self._layer(block, 512, num_layers[2], stride=2)
        self.layer7 = self._layer(block, 512, num_layers[3], stride=2)  # additional layer for ResNet34
        self.averagePool = nn.AvgPool2d(kernel_size=1, stride=1)
        self.fc = nn.Linear(512 * block.expansion, num_dataclasses)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

    def _layer(self, block, planes, num_layers, stride=2):
        dim_change = None
        if stride != 1 or planes != self.input_planes * block.expansion:
            dim_change = nn.Sequential(
                nn.Conv2d(self.input_planes, planes * block.expansion, kernel_size=1, stride=stride),
                nn.BatchNorm2d(planes * block.expansion))
        netLayers = []
        netLayers.append(block(self.input_planes, planes, stride=stride, dim_change=dim_change))
        self.input_planes = planes * block.expansion
        for i in range(1, num_layers):
            netLayers.append(block(self.input_planes, planes))
            self.input_planes = planes * block.expansion

        return nn.Sequential(*netLayers)

    def forward(self, x):
        out2 = self.layer3(x)
        out2 = out2 + x  # adding the residual inputs -- downsampling not required in this layer
        x3 = F.relu(out2)

        x4 = self.layer4(x3)
        x5 = self.layer5(x4)
        x6 = self.layer6(x5)
        x7 = self.layer7(x6)  # additional layer for ResNet34

        x8 = F.avg_pool2d(x7, 1)
        x9 = x8.view(x8.size(0), -1)
        y_hat = self.fc(x9)

        return y_hat
    

class LeNet_PFSL_front(nn.Module):
    def __init__(self):
        super(LeNet_PFSL_front, self).__init__()
        # First block - convolutional
        self.block1 = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=6, kernel_size=5),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

    def forward(self, x):
        x = x.cuda()
        x = self.block1(x)
        return x


class LeNet_PFSL_center(nn.Module):
    def __init__(self):
        super(LeNet_PFSL_center, self).__init__()
        # This block now correctly contains only the second convolutional and pooling layer.
        self.block2 = nn.Sequential(
            nn.Conv2d(in_channels=6, out_channels=16, kernel_size=5),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
    def forward(self, x):
        x = self.block2(x)
        return x


class LeNet_PFSL_back(nn.Module):
    def __init__(self, num_dataclasses=10):
        super(LeNet_PFSL_back, self).__init__()
        # The fully connected block now has the correct input dimension (256).
        self.block3 = nn.Sequential(
            nn.Linear(in_features=256, out_features=120),
            nn.ReLU(),
            nn.Linear(in_features=120, out_features=84),
            nn.ReLU(),
            nn.Linear(in_features=84, out_features=num_dataclasses)
        )

    def forward(self, x):
        # The input 'x' from the center model is a 4D tensor.
        # We flatten it here before passing it to the fully connected layers.
        # For MNIST (28x28 input), the size is (batch_size, 16, 4, 4).
        x = x.view(x.size(0), -1)
        x = self.block3(x)
        return x


class ResNet18Complete(nn.Module):
    def __init__(self, input_channels=3, pretrained=False, num_dataclasses=10):
        """
        一个完整的、未分割的ResNet-18模型。
        它整合了原有的 ResNet18ClientNetwork 和 ResNet18ServerNetwork 的所有功能。

        :param input_channels: 输入图像的通道数 (例如, CIFAR-10 为 3, MNIST 为 1)。
        :param pretrained: 是否加载在 ImageNet 上预训练的权重。
        :param num_dataclasses: 最终分类任务的类别数。
        """
        super(ResNet18Complete, self).__init__()

        # 加载基础的 ResNet-18 模型
        base_model = models.resnet18(pretrained=pretrained)
        model_children = list(base_model.children())

        # --- Part 1: 来自 ResNet18ClientNetwork 的逻辑 ---
        self.input_channels = input_channels
        if self.input_channels == 1:
            self.conv_channel_change = nn.Conv2d(1, 3, kernel_size=3, stride=1, padding=1, bias=False)
        else:
            self.conv_channel_change = None  # 如果是3通道则不需要转换

        # 客户端模型部分: conv1, bn1, relu, maxpool
        self.front_model = nn.Sequential(*model_children[:4])

        # --- Part 2: 来自 ResNet18ServerNetwork 的逻辑 ---
        # 服务器模型部分: layer1, layer2, layer3, layer4, avgpool, flatten, linear
        server_layers = list(model_children[4:-1])
        server_layers.extend([
            nn.Flatten(),
            nn.Linear(in_features=512, out_features=num_dataclasses)
        ])
        self.server_model = nn.Sequential(*server_layers)

        # --- 参数冻结逻辑 (合并) ---
        if pretrained:
            # 冻结客户端部分
            for param in self.front_model.parameters():
                param.requires_grad = False

            # 冻结服务器端的前两个ResNet Block (layer1, layer2)
            # server_model的子模块索引: 0:layer1, 1:layer2, 2:layer3, 3:layer4...
            layers_to_freeze = list(self.server_model.children())[:2]
            for layer in layers_to_freeze:
                for param in layer.parameters():
                    param.requires_grad = False

            # layer3, layer4, 和最后的分类层默认是可训练的

    def forward(self, x):
        """定义完整的端到端前向传播路径。"""
        # 确保输入在正确的设备上
        if next(self.parameters()).is_cuda:
            x = x.cuda()

        # 1. (可选) 通道转换
        if self.conv_channel_change is not None:
            x = self.conv_channel_change(x)

        # 2. 通过模型的前半部分
        x = self.front_model(x)

        # 3. 通过模型的后半部分
        x = self.server_model(x)

        return x


class ResNet18Complete_MOON(nn.Module):
    def __init__(self, input_channels=3, pretrained=False, num_dataclasses=10, out_dim=256):
        """
        一个完整的、为 MOON 算法设计的 ResNet-18 模型。
        它现在包含一个基础编码器、一个投影头和一个分类器。

        :param out_dim: 投影头的输出维度，用于对比学习。
        """
        super(ResNet18Complete_MOON, self).__init__()

        base_model = models.resnet18(pretrained=pretrained)
        model_children = list(base_model.children())

        self.input_channels = input_channels
        if self.input_channels == 1:
            self.conv_channel_change = nn.Conv2d(1, 3, kernel_size=3, stride=1, padding=1, bias=False)
        else:
            self.conv_channel_change = None

        # 1. 基础编码器 (Base Encoder)
        # 包含从 conv1 到 avgpool 之前的所有层
        self.features = nn.Sequential(*model_children[:-1])
        num_ftrs = base_model.fc.in_features  # 获取ResNet倒数第二层的特征维度 (512)

        # 2. 投影头 (Projection Head)
        # 用于将基础特征映射到对比学习的表示空间
        self.projection_head = nn.Sequential(
            nn.Linear(num_ftrs, num_ftrs),
            nn.ReLU(),
            nn.Linear(num_ftrs, out_dim)
        )

        # 3. 分类器 (Classifier)
        # 用于最终的监督学习分类任务
        self.classifier = nn.Linear(out_dim, num_dataclasses)

    def forward(self, x):
        """
        定义前向传播路径，现在返回三个值。
        """
        if self.conv_channel_change is not None:
            x = self.conv_channel_change(x)

        # h: 基础编码器的输出
        h = self.features(x)
        h = torch.flatten(h, 1)

        # rep: 投影头的输出，用于对比学习
        rep = self.projection_head(h)

        # out: 分类器的输出，用于监督学习
        out = self.classifier(rep)

        # 返回三个值以匹配MOON客户端的解包需求
        return h, rep, out


# 请将以下代码添加到 models.py 文件的末尾

class LeNet_MOON(nn.Module):
    """
    一个完整的、为 MOON 算法设计的 LeNet 模型。
    它包含一个基础编码器、一个投影头和一个分类器，专门用于MNIST/FMNIST等数据集。
    """

    def __init__(self, num_dataclasses=10, out_dim=256):
        super(LeNet_MOON, self).__init__()
        # 1. 基础编码器 (Base Encoder) - 经典的LeNet卷积层
        self.features = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=6, kernel_size=5),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(in_channels=6, out_channels=16, kernel_size=5),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        # LeNet在处理28x28图像后，输出的特征维度是 16 * 4 * 4 = 256
        num_ftrs = 256
        # 2. 投影头 (Projection Head)
        # 用于将基础特征映射到对比学习的表示空间
        self.projection_head = nn.Sequential(
            nn.Linear(num_ftrs, num_ftrs),
            nn.ReLU(),
            nn.Linear(num_ftrs, out_dim)
        )
        # 3. 分类器 (Classifier)
        # 用于最终的监督学习分类任务
        self.classifier = nn.Linear(out_dim, num_dataclasses)

    def forward(self, x):
        """
        定义前向传播路径，返回三个值以匹配MOON客户端的需求。
        """
        # h: 基础编码器的输出
        h = self.features(x)
        h = torch.flatten(h, 1)
        # rep: 投影头的输出，用于对比学习
        rep = self.projection_head(h)
        # out: 分类器的输出，用于监督学习
        out = self.classifier(rep)
        return h, rep, out
