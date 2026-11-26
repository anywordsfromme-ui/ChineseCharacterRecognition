
samples = [
    "21 00",
    "a1 a2",
    "a1 a3",
    "a1 b0",
    "a8 47",
    "a8 48",
    "b7 ff",
]

for sample in samples:
    raw = bytes.fromhex(sample)

    print(f"\nBytes: {sample}")

    for encoding in ("gb2312", "gbk", "gb18030"):
        for name, data in (
            ("original", raw),
            ("reversed", raw[::-1]),
        ):
            try:
                result = data.decode(encoding)
                print(f"  {encoding:8} {name:8}: {result!r}")
            except UnicodeDecodeError:
                print(f"  {encoding:8} {name:8}: INVALID")
