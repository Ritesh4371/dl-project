import torch
import torch.nn as nn

class CustomObjectDetectionModel(nn.Module):
    def __init__(self, input_channels=3, num_classes=10, architecture_config=None):
        super().__init__()
        self.input_channels = input_channels
        self.num_classes = num_classes

        if architecture_config is None:
            architecture_config = {
                "backbone": [64, 128, 256],
                "neck": [512, 256],
                "head": [128, 64],
            }

        self.architecture_config = architecture_config
        self._build_model()

    def _build_model(self):
        # Feature Extraction Backbone
        self.backbone = self._build_layers(
            self.input_channels,
            self.architecture_config["backbone"],
            activation="relu",
        )

        # Neck (connects backbone to head)
        in_features = self.architecture_config["backbone"][-1]
        self.neck = self._build_layers(
            in_features,
            self.architecture_config["neck"],
            activation="relu",
        )

        # Detection Head
        in_features = self.architecture_config["neck"][-1]
        self.head = self._build_layers(
            in_features,
            self.architecture_config["head"],
            activation="relu",
        )

        # Output layers for bounding boxes and class predictions
        head_out = self.architecture_config["head"][-1]
        self.bbox_regressor = nn.Sequential(
            nn.Linear(head_out, 128),
            nn.ReLU(),
            nn.Linear(128, 4),  # x, y, w, h
        )
        self.class_classifier = nn.Sequential(
            nn.Linear(head_out, 128),
            nn.ReLU(),
            nn.Linear(128, self.num_classes),
        )

    def _build_layers(self, in_features, layer_sizes, activation="relu"):
        layers = []
        for out_features in layer_sizes:
            layers.append(nn.Linear(in_features, out_features))
            if activation == "relu":
                layers.append(nn.ReLU())
            elif activation == "elu":
                layers.append(nn.ELU())
            in_features = out_features
        return nn.Sequential(*layers)

    def forward(self, x):
        # Flatten input if needed
        if len(x.shape) > 2:
            x = x.view(x.size(0), -1)

        x = self.backbone(x)
        x = self.neck(x)
        x = self.head(x)

        bbox = self.bbox_regressor(x)
        classes = self.class_classifier(x)

        return bbox, classes

    def get_architecture_summary(self):
        return {
            "input_channels": self.input_channels,
            "num_classes": self.num_classes,
            "backbone": self.architecture_config["backbone"],
            "neck": self.architecture_config["neck"],
            "head": self.architecture_config["head"],
        }


class SimpleConvDetector(nn.Module):
    """Simpler CNN-based detector for image input."""
    def __init__(self, input_channels=3, num_classes=10, channels=None):
        super().__init__()
        if channels is None:
            channels = [64, 128, 256, 512]

        self.conv1 = nn.Conv2d(input_channels, channels[0], kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(channels[0], channels[1], kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(channels[1], channels[2], kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.relu = nn.ReLU()

        self.fc_size = channels[2] * 4 * 4  # Assuming 32x32 input
        self.fc1 = nn.Linear(self.fc_size, channels[3])
        self.fc2 = nn.Linear(channels[3], 256)

        self.bbox_head = nn.Linear(256, 4)
        self.class_head = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.pool(x)
        x = self.relu(self.conv2(x))
        x = self.pool(x)
        x = self.relu(self.conv3(x))
        x = self.pool(x)

        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))

        bbox = self.bbox_head(x)
        classes = self.class_head(x)

        return bbox, classes
