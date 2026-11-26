
import struct
from pathlib import Path

path = Path("datasets/raw/train/1001-f.gnt")

with path.open("rb") as f:
    index = 0
    records = []

    while True:
        offset = f.tell()
        header = f.read(10)

        if not header:
            break

        if len(header) != 10:
            print("Incomplete header:", offset)
            break

        size = struct.unpack("<I", header[:4])[0]
        tag = header[4:6]
        width, height = struct.unpack("<HH", header[6:10])

        expected = 10 + width * height

        if size != expected:
            print("Invalid size:", index, offset, size, expected)
            break

        records.append({
            "index": index,
            "offset": offset,
            "size": size,
            "tag": tag.hex(" "),
            "width": width,
            "height": height,
        })

        f.seek(size - 10, 1)
        index += 1

        if index > 100000:
            break

for record in records:
    tag = bytes.fromhex(record["tag"])

    if tag[1] == 0:
        continue

    valid_original = False
    valid_reversed = False

    try:
        tag.decode("gb2312")
        valid_original = True
    except UnicodeDecodeError:
        pass

    try:
        tag[::-1].decode("gb2312")
        valid_reversed = True
    except UnicodeDecodeError:
        pass

    if not valid_original and not valid_reversed:
        print("\nInvalid tag found:")
        print(record)

        position = record["index"]

        print("\nNeighboring records:")

        for item in records[max(0, position - 5):position + 6]:
            print(item)

        break

print("\nTotal records scanned:", len(records))
