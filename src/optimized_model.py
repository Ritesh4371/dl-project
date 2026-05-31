import torch
import torch.nn as nn

class ConvBlock(nn.Module):
    """Optimized conv block with batch norm and dropout."""
    def __init__(self, in_channels, out_channels, kernel_size=3, dropout_rate=0.0):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout2d(dropout_rate) if dropout_rate > 0 else None

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        if self.dropout:
            x = self.dropout(x)
        return x

class DepthwiseSeparableConv(nn.Module):
    """Mobile-Net style depthwise separable convolution."""
    def __init__(self, in_channels, out_channels, kernel_size=3, dropout_rate=0.0):
        super().__init__()
        padding = kernel_size // 2

        self.depthwise = nn.Conv2d(
            in_channels, in_channels, kernel_size,
            padding=padding, groups=in_channels
        )
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout2d(dropout_rate) if dropout_rate > 0 else None

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        x = self.relu(x)
        if self.dropout:
            x = self.dropout(x)
        return x

class ImageClassifier(nn.Module):
    """CNN classifier for image data with various optimizations."""
    def __init__(self, input_channels=3, num_classes=10, architecture=None,
                 dropout_rate=0.0, use_batch_norm=True, use_separable=False, l2_reg=0.0):
        super().__init__()
        self.input_channels = input_channels
        self.num_classes = num_classes
        self.use_batch_norm = use_batch_norm
        self.use_separable = use_separable
        self.l2_reg = l2_reg

        if architecture is None:
            architecture = {
                'conv_channels': [32, 64, 128],
                'dense_layers': [256, 128],
            }

        self.architecture = architecture

        # Convolutional layers
        conv_channels = [input_channels] + architecture['conv_channels']
        self.conv_layers = nn.ModuleList()

        for i in range(len(architecture['conv_channels'])):
            in_ch = conv_channels[i]
            out_ch = conv_channels[i + 1]

            if use_separable:
                self.conv_layers.append(
                    DepthwiseSeparableConv(in_ch, out_ch, dropout_rate=dropout_rate)
                )
            else:
                self.conv_layers.append(
                    ConvBlock(in_ch, out_ch, dropout_rate=dropout_rate)
                )

        # Adaptive pooling
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        # Dense layers
        flattened_size = architecture['conv_channels'][-1]
        dense_layers = [flattened_size] + architecture['dense_layers']
        self.dense_layers = nn.ModuleList()
        self.dropout_layers = nn.ModuleList()
        if use_batch_norm:
            self.bn_layers = nn.ModuleList()

        for i in range(len(architecture['dense_layers'])):
            in_size = dense_layers[i]
            out_size = dense_layers[i + 1]

            self.dense_layers.append(nn.Linear(in_size, out_size))
            if use_batch_norm:
                self.bn_layers.append(nn.BatchNorm1d(out_size))
            self.dropout_layers.append(nn.Dropout(dropout_rate))

        # Output layer
        final_dense = architecture['dense_layers'][-1]
        self.classifier = nn.Linear(final_dense, num_classes)

    def forward(self, x):
        # Convolutional path
        for conv in self.conv_layers:
            x = conv(x)
            x = nn.functional.max_pool2d(x, 2, stride=2)

        # Global average pooling
        x = self.pool(x)
        x = x.view(x.size(0), -1)

        # Dense layers
        for i, dense in enumerate(self.dense_layers):
            x = dense(x)
            if self.use_batch_norm and hasattr(self, 'bn_layers'):
                x = self.bn_layers[i](x)
            x = nn.functional.relu(x)
            x = self.dropout_layers[i](x)

        # Output
        x = self.classifier(x)
        return x

    def get_l2_regularization(self):
        """Calculate L2 regularization loss."""
        l2_loss = 0.0
        for param in self.parameters():
            l2_loss += torch.norm(param)
        return self.l2_reg * l2_loss

    def count_parameters(self):
        """Count total and trainable parameters."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, trainable

class LightweightClassifier(nn.Module):
    """Ultra-lightweight classifier for mobile/edge deployment."""
    def __init__(self, input_channels=3, num_classes=10, width_mult=1.0, dropout_rate=0.0):
        super().__init__()
        self.input_channels = input_channels
        self.num_classes = num_classes
        self.width_mult = width_mult

        def make_divisible(v, divisor=8):
            new_v = max(divisor, int(v + divisor / 2) // divisor * divisor)
            return new_v

        channels = [
            make_divisible(32 * width_mult),
            make_divisible(64 * width_mult),
            make_divisible(128 * width_mult),
        ]

        # Lightweight depthwise separable blocks
        self.features = nn.Sequential(
            ConvBlock(input_channels, channels[0], dropout_rate=dropout_rate),
            nn.MaxPool2d(2, 2),

            DepthwiseSeparableConv(channels[0], channels[1], dropout_rate=dropout_rate),
            nn.MaxPool2d(2, 2),

            DepthwiseSeparableConv(channels[1], channels[2], dropout_rate=dropout_rate),
            nn.AdaptiveAvgPool2d((1, 1)),
        )

        # Lightweight head
        self.classifier = nn.Sequential(
            nn.Linear(channels[2], 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def count_parameters(self):
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, trainable
