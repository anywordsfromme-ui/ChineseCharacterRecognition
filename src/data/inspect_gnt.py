import struct
from pathlib import Path

path = Path("datasets/raw/train/1001-f.gnt")

with path.open("rb") as f:
    for i in range(110):
        offset = f.tell()
        header = f.read(10)

        if len(header) < 10:
            break

        sample_size = struct.unpack("<I", header[:4])[0]
        tag = header[4:6]
        width, height = struct.unpack("<HH", header[6:10])

        expected_size = 10 + width * height

        if 85 <= i <= 100:
            print(
                f"Sample: {i + 1}",
                f"Offset: {offset}",
                f"Size: {sample_size}",
                f"Tag: {tag.hex(' ')}",
                f"Dimensions: {width}x{height}",
                f"Expected: {expected_size}",
            )

            for name, raw in [
                ("Original", tag),
                ("Reversed", tag[::-1]),
            ]:
                try:
                    print(f"  {name}: {raw.decode('gb2312')!r}")
                except UnicodeDecodeError:
                    print(f"  {name}: INVALID")

        if sample_size != expected_size:
            print("INVALID RECORD SIZE!")
            break

        f.seek(sample_size - 10, 1)