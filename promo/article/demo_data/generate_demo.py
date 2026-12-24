"""Generate two synthetic VITAL SIGNS (VS) sas7bdat files for article screenshots.

All values are fabricated demo data; no real study data is used.
The binary template is a public pandas test fixture (iris-like layout); its
column names and all cell values are overwritten below.
"""
import math
import os
import struct

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = os.path.join(HERE, "_samples", "charset_utf8_parso.sas7bdat")
OUT_LEFT = os.path.join(HERE, "demo_left", "VS_20261201.sas7bdat")
OUT_RIGHT = os.path.join(HERE, "demo_right", "VS_20261215.sas7bdat")

ROW_START = 65720
ROW_LEN = 48
ROWS = 150

NAME_PATCHES = [
    (130132, 11, b"HEIGHT_CM  "),
    (130164, 10, b"WEIGHT_KG "),
    (130196, 11, b"SYSBP      "),
    (130228, 10, b"DIABP     "),
    (130260, 7, b"GROUP  "),
]

MISSING_STD = 0xFFFFFE0000000000
MISSING_A = 0xFFFFFD0000000000


def text16(s: str) -> bytes:
    raw = s.encode("utf-8")
    assert len(raw) <= 16, s
    return raw + b" " * (16 - len(raw))


def build_rows():
    left = []
    for i in range(ROWS):
        height = round(152.0 + (i * 7) % 33 + (i % 4) * 0.3, 1)
        weight = round(48.0 + (i * 11) % 38 + (i % 3) * 0.2, 1)
        sysbp = float(108 + (i * 13) % 26)
        diabp = float(66 + (i * 7) % 16)
        group = "试验组" if i % 2 == 0 else "对照组"
        left.append([height, weight, sysbp, diabp, group])
    left[5][3] = MISSING_A  # 第 6 行：左侧为特殊缺失 .A
    return left


def to_row(values):
    parts = []
    for v in values[:4]:
        if isinstance(v, int):  # missing sentinel
            parts.append(struct.pack("<Q", v))
        else:
            parts.append(struct.pack("<d", v))
    parts.append(text16(values[4]))
    row = b"".join(parts)
    assert len(row) == ROW_LEN
    return row


def write_file(path, rows, base):
    data = bytearray(base)
    for off, length, name in NAME_PATCHES:
        assert len(name) == length
        data[off:off + length] = name
    for i, vals in enumerate(rows):
        start = ROW_START + i * ROW_LEN
        data[start:start + ROW_LEN] = to_row(vals)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)


def main():
    with open(TEMPLATE, "rb") as f:
        base = f.read()
    left = build_rows()
    right = [list(r) for r in left]

    right[1][1] = 63.2            # 第 2 行 体重变更
    right[2][2] = 142.0           # 第 3 行 收缩压变更
    right[3][4] = "试验组"         # 第 4 行 组别变更（字符级差异）
    right[4][3] = MISSING_STD     # 第 5 行 舒张压 .A -> .
    right[5][3] = 78.0            # 第 6 行 舒张压 .A -> 78
    right[6][4] = "对照组"         # 第 7 行 组别变更（字符级差异）
    right[7][0] = 169.5           # 第 8 行 身高 + 体重同时变更
    right[7][1] = 58.2
    right[20][1] = right[20][1] + 1.5   # 第 21 行 体重变更
    right[42][4] = "对照组" if right[42][4] == "试验组" else "试验组"
    right[99][2] = 135.0          # 第 100 行 收缩压变更

    write_file(OUT_LEFT, left, base)
    write_file(OUT_RIGHT, right, base)
    print("written", OUT_LEFT, OUT_RIGHT)


if __name__ == "__main__":
    main()
