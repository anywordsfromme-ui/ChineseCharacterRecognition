from pathlib import Path
from collections import Counter
from src.data.gnt_reader import read_gnt

path = sorted(Path("datasets/raw/train").rglob("*.gnt"))[0]

labels = Counter()
total = 0

for image, label in read_gnt(path):
    labels[label] += 1
    total += 1

print("Total samples:", total)
print("Unique classes:", len(labels))
print("First 30 labels:", list(labels.keys())[:30])
print("Chinese characters:", sum(
    1 for label in labels
    if "\u4e00" <= label <= "\u9fff"
))