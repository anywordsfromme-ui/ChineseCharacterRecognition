import torch
import torch.nn as nn

from src.models.cnn import CNN
from src.models.resnet import ResNetModel
from src.training.config import TrainingConfig
from src.training.train import create_dataloaders


def test_model(model, images, labels, num_classes):
    model.train()

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.001,
    )

    outputs = model(images)

    assert outputs.shape == (len(labels), num_classes)
    assert torch.isfinite(outputs).all()

    loss = criterion(outputs, labels)

    assert torch.isfinite(loss)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    print(f"Output shape: {outputs.shape}")
    print(f"Loss: {loss.item():.4f}")
    print("Forward: OK")
    print("Backward: OK")
    print("Optimizer step: OK")


def main():
    config = TrainingConfig()

    train_loader, _, device = create_dataloaders(config)

    images, labels = next(iter(train_loader))

    images = images.to(device)
    labels = labels.to(device)

    models = {
        "CNN": CNN(num_classes=config.num_classes),
        "ResNet18": ResNetModel(num_classes=config.num_classes),
    }

    for name, model in models.items():
        print(f"\nTesting {name}")
        model = model.to(device)

        test_model(
            model,
            images,
            labels,
            config.num_classes,
        )

        del model

    print("\nAll training tests passed.")


if __name__ == "__main__":
    main()
