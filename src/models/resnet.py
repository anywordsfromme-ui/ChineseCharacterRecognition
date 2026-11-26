
import torch.nn as nn
from torchvision.models import resnet18


class ResNetModel(nn.Module):

    def __init__(self, num_classes=3755):
        super().__init__()

        self.model = resnet18(weights=None)

        # 1 канал вместо 3 RGB
        self.model.conv1 = nn.Conv2d(
            1,
            64,
            kernel_size=7,
            stride=2,
            padding=3,
            bias=False
        )

        # Количество выходных классов
        self.model.fc = nn.Linear(
            self.model.fc.in_features,
            num_classes
        )

    def forward(self, x):
        return self.model(x)
