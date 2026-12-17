"""Compare actual Word math nodes with a visual transcription, outside the converter."""

import argparse
import json
import re
from difflib import SequenceMatcher
from pathlib import Path
from zipfile import ZipFile

from docx.oxml.ns import qn
from lxml import etree as ET

from .scan_benchmark import read_math

# Each line describes one native equation. A vertical bar separates system rows.
# Labels within the surrounding Chinese prose are outside the equation itself.
TRUTH = {
    "algebra": """(1)x·x^{2}·x^{3}-(-x)^{6}+(x^{3})^{2}
(2)(-x^{2})^{3}÷x+x^{2}·x^{3}+x·(2x^{2})^{2}
(1)(4y-1)(5-y)
(2)(3x+2y)(2x-3y)-3x(3x-2y)
(1)x-y=3|3x-5y=13
(2)[x/2]-[2y+1/3]=1|x+4y=8
(1)4x≤3x+7
(2)2x+1≥-1|[3x-1/2]<x+1
(1)-[1/3]a^{2}b·[2/3]a^{2}b^{3}·(-[3/5]ab^{3})^{2}
(2)a^{2}·a^{3}+(a^{2})^{3}-(-2a^{3})^{2}
(1)x^{2}(x+2)-(2x-2)(x+3)
(2)(3x+1)(x+2)-3x^{2}
(1)x=2-y|2x+4y=14
(2)3x-5y=18|4x+2y=-2
(1)2(x-1)-2≤3(x-1)
(2)5x-1>3(x+1)①|[1/2]x-1≤7-[3/2]x②""",
    "unseen": """(1)-a^{4}·a^{3}·a+(a^{2})^{4}-(-2a^{4})^{2}
(2)(-2x^{2})^{3}-x·x^{5}+(-3x^{3})^{2}
(1)[1/4]x(-4x^{2}+2x-8)-([1/2]x-1)
(2)2x(x-4)-(3x-1)(x+3)
(1)y=2x-3|5x+y=11
(2)[x/2]-[y+1/3]=1|3x+2y=10
(1)3-2(x-4)>3x-1
(2)3x+1<x-3|[1+x/2]≤[1+2x/3]+1
(1)a^{3}·a^{4}·2a-(a^{2})^{4}+(-3a^{4})^{2}
(2)2x·x^{2}·x^{3}+(-x^{2})^{3}+(-2x^{3})^{2}
(1)2m([1/2]m-1)-m(m+1)
(2)([3/4]x^{2}y-[1/2]xy^{2}-[5/6]y^{3})(-4xy^{2})
(1)x=y-1|x+y=3
(2)3x-y=4|2x+3y=-1
(1)[y-1/2]≥2-[y+2/5]
[x-3/2]+3≥x+1|1-3(x-1)<8-x""",
    "hold": """(1)(-3x^{3})^{3}-x^{2}·x^{4}-(x^{2})^{3}
(2)2(a^{2})^{4}-a(a^{2})^{2}·a^{3}-(-a)^{3}·(-a^{2})^{2}·(-a)
(1)(x+2)(x-4)+(x+2)
(2)-8x^{2}-[6-2x(x-3y)]+6(x+1)(x+y)
(1)x+y=6|x-y=2
(2)x+2=3y|2x=3y
(1)[x/2]-[x-1/3]≥1
(2)5x-7<3(x+1)|[1/2]x-1≥7-[3/2]x
a^{m}=2^{2},b^{m}=4
(a^{2}b)^{m}
(1)(-x+2y)(-x-2y)-x(x-y)
(2)(-x+1)(x+1)-(x-3)(3x+1)
(1)x-y=3|x-3y=-1
(2)2x+3y=16|3x-2y=11
(1)3(x-2)≤5x+4
(2)2x-1>x+1|x+8≤4x-1""",
    "blind": """x^{3n}=3
(2x^{n})^{6}+(-3x^{2n})^{3}
(1)(2a+b)(2a-b)(4a^{2}+b^{2})
(2)4(2a+1)(2a-1)(a^{2}+[1/4])
(1)x-y=13|x=6y-7
(2)x+2y=8|x-2y=-4
(1)x-y=13|x=6y-7
(2)x+2y=8|x-2y=-4
x^{2n}=2
(3x^{3n})^{2}-4(x^{2})^{2n}
(1)(2a-1)^{2}-2(a-3)(a+1)
(2)(a-1)^{2}+a(a+2)
(1)3x+y=5|4x-y=9
(2)2x+y=13|4x-3y=11
(1)4x-1≥6x+3
(2)[2x+1/3]>-3|1-2x>5""",
    "control": """3x=2,3y=5
3x+y+32x+3y
(1)(a+n)^{0}·(-ab)^{2}-(2a^{2}b^{3}+a^{4}b^{3})÷a^{2}b
(2)(9a^{3}b-6a^{2}b^{2}+3ab)÷3ab+3ab
(1)x+y=10|x-y=2
(2)2x-y=9|3x+2y=17
(1)[2+x/2]≥[2x-1/3]
(2)x-5>1+2x①|3x+2≤4x②
(1)-(a^{2}b^{3})^{n}
(2)(-4x^{3})^{2}-[(2x)^{2}]^{3}
(a-b)^{2}=15,ab=-[5/2]
a^{4}+b^{4}
(1)y=2x-3①|3x+2y=8②
(2)[1/2]x-[3/2]y=-1①|2x+y=3②
(1)[2x-1/3]≥x+1
(2)2x>-1|3(x-1)≤x+1""",
}
TRUTH["algebra10"] = "\n".join(
    TRUTH[k] for k in ("algebra", "unseen", "hold", "blind", "control")
)
# Independent test, pages 17 and 18. The source for problem 4 on page 17
# has ambiguous dots/commas, so count both parts as unmatched conservatively.
TRUTH["testset"] = """(1)(-[3/2]x^{2}y^{2})^{3}+3([3/2]x^{3}y^{3})^{2}
(2)2(x^{2})^{3}·x^{3}-(3x^{3})^{3}+(5x)^{2}·x^{7}
x+y=6,xy=5
(1)x^{2}-3xy+y^{2}
(2)x^{4}+y^{4}
(1)3x+4y=19|x-y=4
(2)[m+n/2]+[m-n/3]=1|(m+n)-5(m-n)=2
<uncertain:17.4.1>
<uncertain:17.4.2>
(1)x^{2}·x^{4}+(x^{3})^{2}
(2)(a^{3})^{3}·(a^{4})^{3}
a+b=4,ab=-5
(1)a^{2}+b^{2}
(2)(a-b)^{2}
(1)x=1+y|2x+3y=-3
(2)2x-7y=40|3x-8y=50
(1)1-[x+6/2]<[2x+1/3]
(2)2(x+1)>-4|3-x≥x-5"""


# V6 diagnostic pages 21, 22, 24 and 27, in source reading order. These strings
# are used only to score the exported Office Math nodes.
TRUTH["unseen6"] = """(1)([1/3]×10^{5})^{3}×(9×10^{3})^{3}
(2)(-1[2/5])^{8}×0.25^{5}×([5/7])^{8}×(-4)^{5}
(a-b)^{2}=13,ab=3
(a+b)^{2}
3(a^{2}+b^{2})
(1)3x=1-y|2x-y=4
(2)x+4y=14|[x/2]+[y/3]=2
(1)6x+16>2x-4
(2)2x-3(x-1)≥-8|[2x-1/3]>[x/2]+1
10^{a}=3,10^{b}=2
(1)10^{2a}+10^{3b}
(2)10^{2a+3b}
a+b=5,ab=6
a^{2}+b^{2}
(a-b)^{2}
(1)y=2x-3|3x+2y=8
(2)3x+2y=7|6x-2y=11
(1)[x-2/3]≥[3x-1/2]-2
(2)3(x+2)>x-2|x-1≤[1+x/2]
2x+5y-3=0
4^{x}·32^{y}
a+b=3,ab=1
(1)a^{2}+b^{2}
(2)(a-b)^{2}
(1)2x+5y=-14|2x-y=-2
(2)3(x+1)=2y-7|[2x+1/3]=-[1/2]y
(1)[x+3/5]<[2x-5/3]-1
(2)[x-8/2]<x-2|x+1≥3(x-1)
(1)a^{2}·a^{4}+(-a^{2})^{3}
(2)6^{m}×36^{2m}÷6^{3m-2}
(a+3)(a-3)-a(a-4b)+5a^{5}b^{3}÷(-a^{2}b)^{2}
ab=[1/3]
(1)5x+y=11①|2x-y=1②
(2)y-3(x-2)=4①|[1+2x/3]=y-1②
(1)2(2x-1)-(5x-1)≥1
(2)-3(x-2)≥4-x|[1+2x/3]>x-1"""


# New blind split after the diagnostic run (pp. 23,25,26,28).
# The last two comparisons on p.28 have no legible sign in the source.
# Count both as unresolved, even if a decoder happens to guess a plausible sign.
TRUTH["blind"] = """x^{2n}=3
(x^{3n})^{4}
x^{2n+1}·y^{2n+1}=108
xy
x+y=5,xy=4
3(x-y)^{2}
x^{2}+y^{2}
(1)x+y=7|2x+4y=16
(2)x+2y=3|3x-2y=5
(1)1-[x-1/6]≥[2x+1/3]
(2)4(x+1)≤7x+10|3x-15<x-8
(1)-(-2x^{2})^{4}+x^{2}·x^{6}-(-3x^{4})^{2}
(2)(π-3)^{0}-([1/3])^{-2}+(-1)^{2024}
a+b=3,ab=1
(1)a^{2}+b^{2}
(2)(a-b)^{2}
(1)y-x-3=0|7x+5y=39
(2)3(x+1)+4(y-1)=14|3(x+1)-4(y-1)=-2
(1)[1+x/2]≤[1+2x/3]+1
(2)3x+6≥5(x-2)|[x-5/2]-[4x-3/3]<1
(1)a^{3}÷a+3a(a-2b)
(2)([1/4])^{50}×(-4)^{51}÷(-[4/3])^{3}
(1)(-2m+1)(-2m-1)-(m-1)^{2}+(-2m)^{3}÷8m
m^{2}+m-2=0
(1)y=3x-5|-x+2y=15
(2)5x-2y=7|3x+4y=-1
(1)2(x+5)≤3(x-5)
(2)5x+1>3(x+1)|[2x+1/3]≥x-1
(1)x·(-x)^{2}(-x)^{3}
(2)2(x^{2})^{3}+3(-x^{3})^{2}
(1)(x+2)^{2}+(x+2)(x-2)+2x(1-x)
x=[1/2]
(1)4x-3y=11|2x+y=13
(2)3x+4y=-5|5x-6y=17
<illegible sign 28.4.1>
<illegible sign 28.4.2>"""


# V7 holdout pages 12, 15, 29 and 30. In the last pair the scan shows
# a question-mark-like artifact immediately before each circled label.
TRUTH["hold7"] = """a^{x}=4,a^{y}=2
a^{2x+3y}
(1)[(x+y)^{2}+(x+y)(x-y)]÷(2x)
(2)[(x+3y)(x-3y)-(x-y)^{2}]÷2y
(1)x-2y=0|2x+3y=21
(2)3(a+1)+2b=10|6a-2(b-1)=13
(1)5x-3x>4
(2)x+3≥1|6x≤1+5x
a^{m}=2,a^{n}=3,a^{p}=6
a^{2m-3n+p}
(1)[x(x^{2}y^{2}-xy)-yx^{2}]÷3x^{2}y
(2)[(x^{2}+y^{2})-(x-y)^{2}+2y(x-y)]÷4y
(1)2x+y=3|3x+y=4
(2)4(x-y-1)=3(1-y)-2|[x/2]+[y/3]=2
(1)5x-9<2x-3
(2)2x+3≥x+11|[2x+5/3]-1<2-x
(1)(-3a^{4})^{2}-a·a^{3}·a^{4}-a^{6}·a^{2}
(2)3(x^{2})^{3}·x^{3}-(x^{3})^{3}+(-x)^{2}·x^{7}
(1)x·(xy)^{2}+(-[1/2]xy^{2})^{3}
x=-4,y=1
(1)2x+3y=-19|x=1-5y
(2)4x-y=9|2x+3y=1
(1)5x-1≤3(x+1)
(2)x+2<6|[x-3/2]≤[2x-5/3]
(1)(a^{2})^{3}·(a^{2})^{4}÷(-a^{2})^{5}
(2)(s-t)^{m}·(s-t)^{m+n}·(t-s)
(1)([1/2]x+y)([1/2]x-y)-(2x-y)(x+2y)+(x-3y)^{2}
x=-[2/3],y=-1
(1)y=2x-3|3x+2y=8
(2)3(x-1)=y+5|5(y-1)=3(x+5)
(1)1+2(x-1)≤3
(2)4(x-1)>3x-2?①|[1+x/2]+[1-x/3]≥1?②"""


# Final V7 evaluation only. Pages 9, 13, 19, 20 were excluded from tuning.
TRUTH["fresh7"] = """x^{m}=3,x^{n}=6
x^{m-n},x^{3m-2n}
(1)x(x-2y)+(x+y)^{2}
(2)(a+2b-1)(a+2b+1)
(1)2x-y=5|7x-3y=20
(2)[x+3y/2]=[3/5]|5(x-2y)=-4
(1)3(x+2)<9-2(x-1)
(2)2(x+2)≤3x+3|[x/3]<[x+1/4]
a^{m}=3,a^{n}=6
a^{3m-2n}
(1)(2a^{3}b-ab^{2}+ab)÷ab
(2)(12a^{4}-8a^{3}+4a^{2})÷(2a)^{2}
(1)x+3y=8|5x-3y=4
(2)4x-3(x-y)=7|4y+5(x-y)=3
(1)3(1+x)<2(3-x)
(2)2x-1>x+1|x+8<4x-1
(1)(-a^{2})^{3}·a^{3}+(-a)^{2}·a^{7}
(2)[(3x-2y)^{2}]^{3}·[(2x-3y)^{3}]^{5}
(x+y)^{2}=[7/2],(x-y)^{2}=[5/2]
(x^{2}+1)(y^{2}+1)
(1)2x-y=5|7x-3y=20
(2)-2x+5y=7|-2x+y=3
(1)[x+4/2]-[2x-1/3]>[1/2]
(2)5x-2>3(x+1)|x-2≤14-3x
(1)(-5)^{16}×(-2)^{15}
(2)(-8)^{2024}×(-0.125)^{2025}
x+y=4,xy=3
(1)x^{2}+4xy+y^{2}
(2)x^{4}+y^{4}
(1)[x+1/3]=4y|2(x+1)-y=23
(2)[m/5]-[n/4]=1|[m/3]+[n/2]=-[1/6]
(1)2(2x-3)<5(x-1)
(2)x-3(x-2)≤8|5-[1/2]x>2x"""


# Additional development pages 10 and 14. The two printed labels on p.10
# problem 2 really are both (1). Keep this separate from the original 235.
TRUTH["plus"] = """x^{n}=5,y^{n}=3
(x^{2}y)^{2n}
(1)(a+1)(a-1)(a^{2}-1)-(a^{2}+1)^{2}
(1)(a-2b-1)(a+2b-1)
(1)x-y=7|x+y=9
(2)x+y=5|3(x+y)-y=12
(1)2x-18≤8x
(2)2-3x<4-2x|[2x-1/3]+2≥[3x/2]
8^{m}=4,8^{n}=5
8^{3m+2n}
(1)x^{5}·x^{7}+x^{6}·(-x^{3})^{2}+2x^{14}÷x^{2}
(2)[(-2x^{2}y)^{3}·y^{2}+x^{2}y·(6x^{2}y^{3})^{2}]÷4x^{6}y^{3}
(1)x+y=6|x-y=2
(2)3x-4y=8|x+2y=1
(1)[x+4/3]-[3x-1/2]>1
(2)[(t+2)/5]-[(t-1)/4]≥0|2t-6<3t"""

BOOK = {
    "algebra10": [1, 2, 3, 4, 5, 6, 7, 8, 11, 16],
    "testset": [17, 18],
    "unseen6": [21, 22, 24, 27],
    "blind": [23, 25, 26, 28],
    "fresh7": [9, 13, 19, 20],
    "hold7": [12, 15, 29, 30],
    "plus": [10, 14],
}


def read_equations(xml):
    result = []
    for m in xml.iter(qn("m:oMath")):
        val = read_math(m)
        arr = m.find(".//" + qn("m:eqArr"))
        if arr is not None:
            brace = m.find(".//" + qn("m:begChr"))
            if brace is None or brace.get(qn("m:val")) != "{":
                result.append("<invalid delimiter>")
                continue
            rows = [read_math(row) for row in arr.findall(qn("m:e"))]
            val = val.removesuffix("".join(rows)) + "|".join(rows)
        result.append(re.sub(r"\s+", "", val).replace("−", "-").rstrip(".;；。"))
    return result


def equations(path):
    with ZipFile(path) as z:
        return read_equations(ET.fromstring(z.read("word/document.xml")))


def score_file(path, case=None):
    return compare_equations(equations(path), case or path.stem)


def compare_equations(found, case):
    wanted = TRUTH[case].splitlines()
    hits = {
        i + j
        for i, _, n in SequenceMatcher(
            None, wanted, found, autojunk=False
        ).get_matching_blocks()
        for j in range(n)
    }
    return dict(
        exact_omml=len(hits),
        expected=len(wanted),
        actual=len(found),
        systems=sum("|" in v for v in found),
        unmatched_indices=[i + 1 for i in range(len(wanted)) if i not in hits],
    )


def score_book(path):
    """One section per source page in this single-column scanned workbook."""
    with ZipFile(path) as z:
        body = ET.fromstring(z.read("word/document.xml")).find(qn("w:body"))
    pages = [[]]
    for item in body:
        pages[-1].extend(read_equations(item))
        if item.find("./" + qn("w:pPr") + "/" + qn("w:sectPr")) is not None:
            pages.append([])
    if len(pages) != 30:
        raise ValueError(f"Expected 30 page sections, got {len(pages)}")
    results = {
        name: compare_equations([v for n in nums for v in pages[n - 1]], name)
        for name, nums in BOOK.items()
    }
    return dict(
        groups=results,
        original_235=sum(
            s["exact_omml"] for name, s in results.items() if name != "plus"
        ),
        all_251=sum(s["exact_omml"] for s in results.values()),
        actual=sum(map(len, pages)),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folders", type=Path, nargs="+")
    for folder in p.parse_args().folders:
        if folder.is_file():
            print(json.dumps(score_book(folder), indent=2))
            continue
        print(
            json.dumps(
                {
                    k: score_file(folder / f"{k}.docx")
                    for k in TRUTH
                    if (folder / f"{k}.docx").is_file()
                },
                indent=2,
            )
        )
