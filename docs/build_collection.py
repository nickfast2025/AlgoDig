"""Build the GitHub shelf with the same drawings as the single-file gallery."""
import argparse
import re
from html import escape
from pathlib import Path
from xml.etree import ElementTree

HERE = Path(__file__).resolve().parent
FINDS = [
    ("玉璧", "三个时间窗", "净少错 543 条"),
    ("竹简", "打乱顺序", "连续分段更准"),
    ("铜铃", "白噪声训练", "15 dB 下 86.96%"),
    ("瓷杯", "咖啡馆与路口", "主测试未通过"),
    ("罗盘", "自动选择模型", "AudioMNIST 84.63%"),
    ("金块", "CPU 部署", "中位 1.07 毫秒"),
    ("元宝", "C++ 离线识别", "中位 0.33 毫秒"),
]
FOLLOW_UPS = [
    ("cafe", "本项目待验证", "咖啡馆现场", "现场录音也有效吗？"),
]
CANDIDATES = [
    ("hog", "图像识别", "HOG", "图像平移两像素"),
    ("bm25", "文本检索", "BM25", "方案讨论 · 可试用"),
]


def build():
    html = (HERE / "treasures.html").read_text(encoding="utf-8")
    defs = re.search(r'<defs id="artifacts">.+?</defs>', html, re.S).group()
    slots = dict(re.findall(r'<section data-idea="([^"]+)"><svg [^>]*>(.*?)</svg>', html))
    groups = html.split('<section class="candidates">')
    assert len(groups) == 2
    for block, entries in zip(groups, (FOLLOW_UPS, CANDIDATES)):
        assert re.findall(r'data-idea="([^"]+)"', block) == [entry[0] for entry in entries]
    assert set(slots) == {x[0] for x in FOLLOW_UPS + CANDIDATES}
    assert len(re.findall(r'<g id="item\d+"', defs)) == len(FINDS)
    rows = max((len(FINDS) + len(FOLLOW_UPS) + 3) // 4, len(CANDIDATES))
    height = 98 + 211 * rows
    out = [f'''<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 1120 {height}" width="1120" height="{height}" role="img" aria-labelledby="title desc">
<title id="title">算法考古局 · 项目 001 · Fisher Words</title>
<desc id="desc">左侧是 Fisher Words 的七项进展和待验证的咖啡馆现场录音。右侧是 HOG 和 BM25 两个独立候选项目。</desc>
{defs}
<defs>
 <linearGradient id="paper" x2="0" y2="1"><stop stop-color="#fff9e8"/><stop offset="1" stop-color="#f2e6c9"/></linearGradient>
 <linearGradient id="case" x2=".25" y2="1"><stop stop-color="#234c48"/><stop offset="1" stop-color="#112f30"/></linearGradient>
 <g id="sparkle" fill="#c58424"><path d="M0 -9Q1 0 7 0Q0 1 0 9Q-1 0 -7 0Q-1 -1 0 -9"/></g>
</defs>
<rect width="876" height="{height}" rx="21" fill="url(#case)"/>
<rect x="10" y="10" width="856" height="{height-20}" rx="13" stroke="#b69958" stroke-width="1.5" fill="none"/>
<rect x="890" width="230" height="{height}" rx="21" fill="#303c49"/>
<rect x="899" y="10" width="212" height="{height-20}" rx="13" stroke="#92a1ad" stroke-width="1.5" fill="none"/>
<g font-family="PingFang SC,Microsoft YaHei,Noto Sans CJK SC,sans-serif" text-anchor="middle">
<rect x="24" y="25" width="125" height="40" rx="6" fill="#f7cb78"/>
<text x="86" y="53" font-weight="bold" font-size="23" fill="#173d38">项目 001</text>
<text x="168" y="56" text-anchor="start" fill="#fff7de" font-family="Georgia,serif" font-weight="bold" font-size="37">Fisher Words</text>
<text x="454" y="54" text-anchor="start" fill="#d4e5d9" font-size="22">孤立词识别</text>
<text x="850" y="54" text-anchor="end" fill="#f9dc99" font-size="21" font-weight="bold">{len(FINDS)} 项进展 · {len(FOLLOW_UPS)} 项待验证</text>
<text x="1005" y="54" font-weight="bold" fill="#e1eaf2" font-size="26">独立候选项目</text>''']
    completed = [(None, *find) for find in FINDS]
    for i, (key, name, label, result) in enumerate(completed + FOLLOW_UPS + CANDIDATES):
        candidate = i >= len(FINDS) + len(FOLLOW_UPS)
        if candidate:
            x, y = 904, 80 + (i - len(FINDS) - len(FOLLOW_UPS)) * 211
        else:
            x, y = 22 + (i % 4) * 210, 80 + (i // 4) * 211
        out.append(f'<g transform="translate({x} {y})">')
        if i < len(FINDS):
            out.append(f'''<rect width="202" height="197" rx="9" y="3" fill="#092323"/>
<rect width="202" height="195" rx="9" fill="url(#paper)"/>
<rect x="6" y="6" width="190" height="183" rx="5" fill="none" stroke="#d3b880"/>
<text x="18" y="30" text-anchor="start" font-size="17" font-weight="bold" fill="#896439" font-family="Georgia,serif">{i+1:02d}</text>
<ellipse cx="101" cy="97" rx="43" ry="5" fill="#633d10" fill-opacity=".14"/>
<use xlink:href="#item{i+1}" transform="translate(57 13) scale(2)"/>
<use xlink:href="#sparkle" transform="translate(158 41)"/>
<use xlink:href="#sparkle" transform="translate(48 73) scale(.6)"/>''')
            c1, c2, c3 = "#815524", "#153e38", "#9b3e25" if "未通过" in result else "#3c544e"
        else:
            out.append(f'''<rect x="{10 if candidate else 2}" y="2" width="{182 if candidate else 198}" height="191" rx="9" stroke="#bdcdb7" stroke-dasharray="8 7" stroke-width="2" fill="#ffffff" fill-opacity=".025"/>
<g transform="translate(63 18) scale(1.72)" stroke="#bccebd" fill="none" stroke-width="1.55" stroke-dasharray="3 3" stroke-linejoin="round" stroke-linecap="round">{slots[key]}</g>''')
            c1, c2, c3 = "#edcb83", "#f9f3df", "#c2d5c7"
        out.append(f'''<text x="101" y="122" font-size="17" font-weight="bold" fill="{c1}">{escape(name)}</text>
<text x="101" y="150" font-size="{27 if candidate else 23}" font-weight="bold" fill="{c2}">{escape(label)}</text>
<text x="101" y="176" font-size="17" fill="{c3}">{escape(result)}</text>
</g>''')
    out.append("</g></svg>\n")
    result = "\n".join(out)
    ElementTree.fromstring(result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    path = HERE / "collection.svg"
    image = build()
    if parser.parse_args().check:
        if path.read_text(encoding="utf-8") != image:
            raise SystemExit("Run python docs/build_collection.py and commit collection.svg")
    else:
        path.write_bytes(image.encode("utf-8"))
