
import struct
from pathlib import Path
from collections import Counter

path = Path("datasets/raw/train/1001-f.gnt")

tags = Counter()
records = []
offset = 0

with path.open("rb") as f:
    index = 0

    while True:
        header = f.read(10)

        if not header:
            break

        if len(header) != 10:
            raise ValueError(f"Incomplete header at offset {offset}")

        sample_size = struct.unpack("<I", header[:4])[0]
        tag = header[4:6]
        width, height = struct.unpack("<HH", header[6:10])

        bitmap = f.read(width * height)

        if len(bitmap) != width * height:
            raise ValueError(f"Incomplete bitmap at record {index}")

        if sample_size != 10 + width * height:
            raise ValueError(f"Invalid sample size at record {index}")

        tags[tag.hex(" ")] += 1

        records.append({
            "index": index,
            "offset": offset,
            "tag": tag.hex(" "),
            "width": width,
            "height": height,
        })

        offset += sample_size
        index += 1

print("Total records:", len(records))
print("Unique tags:", len(tags))

print("\nRecords around indexes 90-95:")
for record in records[90:96]:
    print(record)

print("\nRecords around indexes 154-159:")
for record in records[154:160]:
    print(record)

print("\nB7 FF occurrences:")
matches = [r for r in records if r["tag"] == "b7 ff"]
print(matches if matches else "Not found")

print("\nA1 A3 occurrences:")
print([r for r in records if r["tag"] == "a1 a3"])

print("\nA1 B0 occurrences:")
print([r for r in records if r["tag"] == "a1 b0"])
