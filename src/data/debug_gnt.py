import struct
from pathlib import Path

path = Path("datasets/raw/train/1001-f.gnt")

with open(path, "rb") as f:
    for i in range(10000):
        header = f.read(10)

        if len(header) < 10:
            break

        sample_size = struct.unpack("<I", header[:4])[0]
        tag_bytes = header[4:6]
        width, height = struct.unpack("<HH", header[6:10])

        try:
            if tag_bytes[1] == 0:
                label = chr(tag_bytes[0])
            else:
                label = tag_bytes[::-1].decode("gb2312")

        except UnicodeDecodeError as e:
            label = f"DECODE ERROR: {e}"

            print("\nFirst decoding error:")
            print("Sample:", i + 1)
            print("Raw tag:", tag_bytes.hex(" "))
            print("Reversed:", tag_bytes[::-1].hex(" "))
            print("Sample size:", sample_size)
            print("Width:", width)
            print("Height:", height)

            break

        if i < 20 or i % 1000 == 0:
            print(i + 1, tag_bytes.hex(" "), repr(label))

        f.seek(sample_size - 10, 1)