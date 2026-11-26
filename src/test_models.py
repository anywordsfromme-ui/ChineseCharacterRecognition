
import torch

from src.models.cnn import CNN
from src.models.resnet import ResNetModel


def test_models():

    batch_size = 8
    num_classes = 100

    # Имитация входных изображений
    x = torch.randn(batch_size, 1, 64, 64)

    models = {
        "CNN": CNN(num_classes),
        "ResNet18": ResNetModel(num_classes)
    }

    for name, model in models.items():

        model.eval()

        with torch.no_grad():
            output = model(x)

        print(f"\nModel: {name}")
        print("Input:", x.shape)
        print("Output:", output.shape)
        print(
            "Parameters:",
            sum(p.numel() for p in model.parameters())
        )

        assert output.shape == (batch_size, num_classes)

        print("Status: PASS")


if __name__ == "__main__":
    test_models()
