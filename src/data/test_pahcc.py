
import torch

from src.data.pahcc import PaHCCDataset, stratified_split


dataset = PaHCCDataset()

train_dataset, val_dataset = stratified_split(dataset)

print("\nDataset test")
print("Total:", len(dataset))
print("Train:", len(train_dataset))
print("Validation:", len(val_dataset))
print("Classes:", len(dataset.classes))

image, label = dataset[0]

print("\nSample")
print("Image shape:", image.shape)
print("Image dtype:", image.dtype)
print("Image min:", image.min().item())
print("Image max:", image.max().item())
print("Label:", label.item())
print("Character:", dataset.classes[label.item()])

assert image.shape == (1, 64, 64)
assert image.dtype == torch.float32
assert 0 <= label.item() < 1000
assert len(dataset.classes) == 1000

print("\nAll checks passed.")
