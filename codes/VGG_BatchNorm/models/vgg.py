"""
VGG
"""
import numpy as np
import torch
from torch import nn

try:
    from utils.nn import init_weights_
except ImportError:
    from ..utils.nn import init_weights_


def get_activation(name='relu', inplace=True):
    name = name.lower()
    if name == 'relu':
        return nn.ReLU(inplace=inplace)
    if name == 'leaky_relu':
        return nn.LeakyReLU(negative_slope=0.1, inplace=inplace)
    if name == 'elu':
        return nn.ELU(inplace=inplace)
    if name == 'gelu':
        return nn.GELU()
    if name == 'silu':
        return nn.SiLU(inplace=inplace)
    if name == 'mish':
        return nn.Mish(inplace=inplace)
    raise ValueError('Unsupported activation: {}'.format(name))


def conv3x3(in_channels, out_channels, stride=1):
    return nn.Conv2d(
        in_channels,
        out_channels,
        kernel_size=3,
        stride=stride,
        padding=1,
        bias=False,
    )


class ConvBNAct(nn.Module):
    def __init__(self, in_channels, out_channels, activation='relu',
                 stride=1, use_batch_norm=True, dropout=0.0):
        super().__init__()
        layers = [conv3x3(in_channels, out_channels, stride=stride)]
        if use_batch_norm:
            layers.append(nn.BatchNorm2d(out_channels))
        layers.append(get_activation(activation))
        if dropout > 0:
            layers.append(nn.Dropout2d(p=dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, activation='relu',
                 stride=1, use_batch_norm=True, dropout=0.0,
                 use_residual=True):
        super().__init__()
        self.use_residual = use_residual
        self.conv1 = ConvBNAct(
            in_channels,
            out_channels,
            activation=activation,
            stride=stride,
            use_batch_norm=use_batch_norm,
            dropout=dropout,
        )
        self.conv2 = nn.Sequential(
            conv3x3(out_channels, out_channels),
            nn.BatchNorm2d(out_channels) if use_batch_norm else nn.Identity(),
        )
        if use_residual and (stride != 1 or in_channels != out_channels):
            projection = [nn.Conv2d(in_channels, out_channels, kernel_size=1,
                                    stride=stride, bias=False)]
            if use_batch_norm:
                projection.append(nn.BatchNorm2d(out_channels))
            self.shortcut = nn.Sequential(*projection)
        else:
            self.shortcut = nn.Identity()
        self.activation = get_activation(activation)
        self.dropout = nn.Dropout2d(p=dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        out = self.conv1(x)
        out = self.conv2(out)
        if self.use_residual:
            out = out + self.shortcut(x)
        out = self.activation(out)
        return self.dropout(out)

# ## Models implementation
def get_number_of_parameters(model):
    parameters_n = 0
    for parameter in model.parameters():
        parameters_n += np.prod(parameter.shape).item()

    return parameters_n


class VGG_A(nn.Module):
    """VGG_A model

    size of Linear layers is smaller since input assumed to be 32x32x3, instead of
    224x224x3
    """

    def __init__(self, inp_ch=3, num_classes=10, init_weights=True):
        super().__init__()

        self.features = nn.Sequential(
            # stage 1
            nn.Conv2d(in_channels=inp_ch, out_channels=64, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # stage 2
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # stage 3
            nn.Conv2d(in_channels=128, out_channels=256, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.Conv2d(in_channels=256, out_channels=256, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # stage 4
            nn.Conv2d(in_channels=256, out_channels=512, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.Conv2d(in_channels=512, out_channels=512, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # stage5
            nn.Conv2d(in_channels=512, out_channels=512, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.Conv2d(in_channels=512, out_channels=512, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.MaxPool2d(kernel_size=2, stride=2))

        self.classifier = nn.Sequential(
            nn.Linear(512 * 1 * 1, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, num_classes))

        if init_weights:
            self._init_weights()

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x.view(-1, 512 * 1 * 1))
        return x

    def _init_weights(self):
        for m in self.modules():
            init_weights_(m)


class VGG_A_BatchNorm(nn.Module):
    """VGG_A with BatchNorm after each convolution."""

    def __init__(self, inp_ch=3, num_classes=10, init_weights=True,
                 activation='relu'):
        super().__init__()

        def conv_bn_act(in_channels, out_channels):
            return nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_channels),
                get_activation(activation),
            )

        self.features = nn.Sequential(
            conv_bn_act(inp_ch, 64),
            nn.MaxPool2d(kernel_size=2, stride=2),

            conv_bn_act(64, 128),
            nn.MaxPool2d(kernel_size=2, stride=2),

            conv_bn_act(128, 256),
            conv_bn_act(256, 256),
            nn.MaxPool2d(kernel_size=2, stride=2),

            conv_bn_act(256, 512),
            conv_bn_act(512, 512),
            nn.MaxPool2d(kernel_size=2, stride=2),

            conv_bn_act(512, 512),
            conv_bn_act(512, 512),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        self.classifier = nn.Sequential(
            nn.Linear(512 * 1 * 1, 512),
            get_activation(activation, inplace=False),
            nn.Linear(512, 512),
            get_activation(activation, inplace=False),
            nn.Linear(512, num_classes),
        )

        if init_weights:
            self._init_weights()

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x.view(-1, 512 * 1 * 1))
        return x

    def _init_weights(self):
        for m in self.modules():
            init_weights_(m)


class CIFARResidualNet(nn.Module):
    """A compact CIFAR-10 network for Task 1 ablations.

    The default setting is a ResNet-style model with BatchNorm, dropout and
    global average pooling. It is intentionally configurable so the report can
    compare filters, activations, regularization and residual connections.
    """

    def __init__(self, inp_ch=3, num_classes=10, base_channels=64,
                 depth=3, activation='relu', use_batch_norm=True,
                 dropout=0.1, use_residual=True):
        super().__init__()
        if depth < 1:
            raise ValueError('depth must be >= 1')

        channels = [base_channels, base_channels * 2, base_channels * 4]
        self.stem = ConvBNAct(
            inp_ch,
            channels[0],
            activation=activation,
            use_batch_norm=use_batch_norm,
            dropout=0.0,
        )
        self.stage1 = self._make_stage(
            channels[0], channels[0], depth, activation,
            use_batch_norm, dropout, use_residual, stride=1)
        self.stage2 = self._make_stage(
            channels[0], channels[1], depth, activation,
            use_batch_norm, dropout, use_residual, stride=2)
        self.stage3 = self._make_stage(
            channels[1], channels[2], depth, activation,
            use_batch_norm, dropout, use_residual, stride=2)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(channels[2], num_classes)

        self._init_weights()

    @staticmethod
    def _make_stage(in_channels, out_channels, blocks, activation,
                    use_batch_norm, dropout, use_residual, stride):
        layers = [
            ResidualBlock(
                in_channels,
                out_channels,
                activation=activation,
                stride=stride,
                use_batch_norm=use_batch_norm,
                dropout=dropout,
                use_residual=use_residual,
            )
        ]
        for _ in range(1, blocks):
            layers.append(ResidualBlock(
                out_channels,
                out_channels,
                activation=activation,
                stride=1,
                use_batch_norm=use_batch_norm,
                dropout=dropout,
                use_residual=use_residual,
            ))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)

    def _init_weights(self):
        for m in self.modules():
            init_weights_(m)


class CIFARConvNet(nn.Module):
    """VGG-like configurable CNN baseline for Task 1."""

    def __init__(self, inp_ch=3, num_classes=10, channels=(64, 128, 256),
                 activation='relu', use_batch_norm=True, dropout=0.2):
        super().__init__()
        blocks = []
        in_channels = inp_ch
        for out_channels in channels:
            blocks.extend([
                ConvBNAct(in_channels, out_channels, activation,
                          use_batch_norm=use_batch_norm, dropout=dropout),
                ConvBNAct(out_channels, out_channels, activation,
                          use_batch_norm=use_batch_norm, dropout=dropout),
                nn.MaxPool2d(kernel_size=2, stride=2),
            ])
            in_channels = out_channels
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(in_channels, num_classes),
        )
        self._init_weights()

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)

    def _init_weights(self):
        for m in self.modules():
            init_weights_(m)


class VGG_A_Light(nn.Module):
    def __init__(self, inp_ch=3, num_classes=10):
        super().__init__()

        self.stage1 = nn.Sequential(
            nn.Conv2d(in_channels=inp_ch, out_channels=16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2))

        self.stage2 = nn.Sequential(
            nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2))
        '''
        self.stage3 = nn.Sequential(
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2))

        self.stage4 = nn.Sequential(
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1),
            nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2))

        self.stage5 = nn.Sequential(
            nn.Conv2d(in_channels=512, out_channels=512, kernel_size=3, padding=1),
            nn.Conv2d(in_channels=512, out_channels=512, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2))
        '''
        self.classifier = nn.Sequential(
            nn.Linear(32 * 8 * 8, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes))

    def forward(self, x):
        x = self.stage1(x)
        x = self.stage2(x)
        # x = self.stage3(x)
        # x = self.stage4(x)
        # x = self.stage5(x)
        x = self.classifier(x.view(-1, 32 * 8 * 8))
        return x


class VGG_A_Dropout(nn.Module):
    def __init__(self, inp_ch=3, num_classes=10):
        super().__init__()

        self.stage1 = nn.Sequential(
            nn.Conv2d(in_channels=inp_ch, out_channels=64, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.MaxPool2d(kernel_size=2, stride=2))

        self.stage2 = nn.Sequential(
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.MaxPool2d(kernel_size=2, stride=2))

        self.stage3 = nn.Sequential(
            nn.Conv2d(in_channels=128, out_channels=256, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.Conv2d(in_channels=256, out_channels=256, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.MaxPool2d(kernel_size=2, stride=2))

        self.stage4 = nn.Sequential(
            nn.Conv2d(in_channels=256, out_channels=512, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.Conv2d(in_channels=512, out_channels=512, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.MaxPool2d(kernel_size=2, stride=2))

        self.stage5 = nn.Sequential(
            nn.Conv2d(in_channels=512, out_channels=512, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.Conv2d(in_channels=512, out_channels=512, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.MaxPool2d(kernel_size=2, stride=2))

        self.classifier = nn.Sequential(
            nn.Dropout(),
            nn.Linear(512 * 1 * 1, 512),
            nn.ReLU(True),
            nn.Dropout(),
            nn.Linear(512, 512),
            nn.ReLU(True),
            nn.Linear(512, num_classes))

    def forward(self, x):
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.stage5(x)
        x = self.classifier(x.view(-1, 512 * 1 * 1))
        return x


if __name__ == '__main__':
    print(get_number_of_parameters(VGG_A()))
    print(get_number_of_parameters(VGG_A_Light()))
    print(get_number_of_parameters(VGG_A_Dropout()))
