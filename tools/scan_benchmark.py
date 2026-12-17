"""Development-set checks from visual reading of the PDFs. Never imported by the app."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

from docx.oxml.ns import qn
from lxml import etree as ET

# Only these question sets are scored. The last five values must be in a native data table.
TARGETS = {
    "exam": [
        "[2/5]×25%=",
        "[9/8]-[3/4]=",
        "12.12÷3=",
        "1.25×7×8=",
        "[2/7]×[4/5]÷[2/7]×[4/5]=",
        "[13/22]+3.75+[3/11]+1.25",
        "77×[5/76]",
        "[[5/9]-([11/18]-[4/9])]÷[5/6]",
        "x-[3/4]x=1.2",
        "[3/20]:[1/2]=0.8:x",
    ],
    "guandu": [
        "399+199=",
        "0.48÷0.12=",
        "24×37.5%=",
        "5-3.8=",
        "3.5÷[5/7]=",
        "[1/4]+[1/9]=",
        "0.6^{2}=",
        "14.6+3.02+5.4+1.98",
        "[8/17]÷3+[1/3]×[9/17]",
        "20÷[([1/8]+[5/6])×[6/23]]",
        "2.5×12.5×32",
        "x:0.25=0.6:[3/4]",
        "[1/2]x-0.6×3=1.5",
    ],
    "tongzhou": ["[1/2]", "[2/5]", "[3/10]", "[4/17]", "[5/26]"],
}

# Held separate from the original 28 cases so their denominator is stable.
EXTRA_TARGETS = {
    "exam": [
        "[(▲)/20]",
        "245=2×(▲)①+4×(▲)②+5×(▲)③",
        "0.83=8×(▲)④+3×(▲)⑤",
        "[4/9]=4×(▲)⑥",
        "(▲)⑦",
        "(▲)⑧",
        "160-30=(▲)①",
        "0.612-0.3=(▲)②",
        "[6/11]-[3/11]=(▲)③",
    ],
    "wuhua": [
        "[9/()]",
        "840÷12+4080",
        "4.2÷7×[1/6]",
        "[5/6]×[[3/4]÷([7/8]-[3/4])]",
        "40%x=[1/12]",
        "3(x+1.5)=13.5",
        "0.36:x=1.2:5",
    ],
    "panlong": [
        "[1/2]、[1/4]、[1/8]、[1/16]、[1/32]",
        "798+202≈",
        "631÷69≈",
        "8x÷[1/2]=[3/5]",
        "0.5:x=[9/2]:[3/5]",
    ],
    "tongzhou": [
        "(4)([1/3]-[1/4])×[17/36]÷[1/12]",
        "(5)20÷[[4/7]×([1/2]+[3/8])]",
    ],
}


def read_math(node):
    if node.tag == qn("m:t"):
        return node.text or ""
    values = [read_math(e) for e in node]
    if node.tag == qn("m:f"):
        return (
            "["
            + read_math(node.find(qn("m:num")))
            + "/"
            + read_math(node.find(qn("m:den")))
            + "]"
        )
    if node.tag == qn("m:sSup"):
        return (
            read_math(node.find(qn("m:e")))
            + "^{"
            + read_math(node.find(qn("m:sup")))
            + "}"
        )
    return "".join(values)


def expression(m):
    value = read_math(m)
    # Trailing answers use a normal Word equals sign immediately after the formula.
    right = m.getnext()
    if (
        right is not None
        and right.tag == qn("w:r")
        and "".join(right.itertext()).strip() == "="
    ):
        value += "="
    return "".join(value.split()).replace("X", "x").replace("−", "-")


def score(folder, name, *, extra=False):
    with ZipFile(folder / (name + ".docx")) as z:
        xml = ET.fromstring(z.read("word/document.xml"))
    wanted = (EXTRA_TARGETS if extra else TARGETS)[name]
    if name == "tongzhou" and not extra:
        found = [""] * 5
        for row in xml.iter(qn("w:tr")):
            cells = row.findall(qn("w:tc"))
            if len(cells) == 8 and "输出" in "".join(cells[0].itertext()):
                found = [
                    "".join(expression(m) for m in cell.iter(qn("m:oMath")))
                    for cell in cells[2:7]
                ]
                break
        count = sum(a == b for a, b in zip(wanted, found))
    else:
        found = [expression(m) for m in xml.iter(qn("m:oMath"))]
        count = 0
        for target in wanted:
            if target in found:
                found = found[found.index(target) + 1 :]
                count += 1
    return dict(exact_omml=count, expected=len(wanted))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument(
        "--extra", action="store_true", help="check the additional V3 development set"
    )
    args = parser.parse_args()
    print(
        json.dumps(
            {
                str(folder): {
                    k: score(folder, k, extra=args.extra)
                    for k in (EXTRA_TARGETS if args.extra else TARGETS)
                }
                for folder in args.folders
            },
            indent=2,
        )
    )
