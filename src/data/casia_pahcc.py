import numpy as np
from pathlib import Path

index_path = Path("datasets/processed/train_index.npz")

data = np.load(index_path, allow_pickle=False)
casia_classes = set(data["classes"].tolist())

pahcc_classes = {
    bytes.fromhex(folder.name).decode("gb2312")
    for folder in (Path("datasets/raw/PaHCC/d0")).iterdir()
    if folder.is_dir()
}

common = casia_classes & pahcc_classes

print("CASIA classes:", len(casia_classes))
print("PaHCC classes:", len(pahcc_classes))
print("Common classes:", len(common))
print("CASIA only:", len(casia_classes - pahcc_classes))
print("PaHCC only:", len(pahcc_classes - casia_classes))