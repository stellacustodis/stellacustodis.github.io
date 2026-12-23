#!/usr/bin/env python3
"""seo_title 이 있는 글의 공유 카드(1200×630)를 assets/img/og/<slug>.png 로 만든다.

사용: python3 tools/og-image/make.py [slug ...]   (생략하면 전부)
필요: Pillow, Pretendard(~/.local/share/fonts/pretendard). 로고는 social-preview.png 에서 가져온다.
"""
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "assets/img/og"
FONTS = Path.home() / ".local/share/fonts/pretendard"
BG, WHITE, LAVENDER, MUTED, LINE = (20, 17, 38), (255, 255, 255), (196, 181, 253), (154, 148, 184), (58, 50, 92)
LEFT, WIDTH = 80, 1040


def font(weight, size):
    return ImageFont.truetype(str(FONTS / f"Pretendard-{weight}.otf"), size)


def wrap(draw, text, fnt):
    lines, line = [], ""
    for word in text.split(" "):
        trial = f"{line} {word}".strip()
        if line and draw.textlength(trial, font=fnt) > WIDTH:
            lines.append(line)
            line = word
        else:
            line = trial
    return lines + [line]


def fit(draw, text, weight, sizes, max_lines):
    """max_lines 안에 들어가는 가장 큰 크기를 고른다. 안 들어가면 실패시킨다."""
    for size in sizes:
        fnt = font(weight, size)
        lines = wrap(draw, text, fnt)
        if len(lines) <= max_lines and all(draw.textlength(l, font=fnt) <= WIDTH for l in lines):
            return fnt, lines, size
    raise ValueError(f"카드에 들어가지 않는다: {text}")


def front(path):
    head = path.read_text(encoding="utf-8").split("---")[1]

    def get(key):
        m = re.search(rf"^{key}:\s*(.+)$", head, re.M)
        return m.group(1).strip().strip("\"'") if m else ""

    link = re.search(r"^permalink:\s*/posts/([^/\n]+)", head, re.M)
    # 파일 이름 규칙은 _plugins/seo-hook.rb 와 같다: 소문자, 영숫자가 아닌 글자는 -
    slug = re.sub(r"[^a-z0-9]+", "-", (link.group(1) if link else path.stem[11:]).lower()).strip("-")
    return slug, get("seo_title"), get("title")


def make(job):
    slug, seo, title = job
    head, _, core = seo.partition(": ")
    head = re.sub(r"논문 리뷰( \d+편)?", lambda m: m.group(0).replace(" ", "\u00a0"), head)  # 줄바꿈으로 갈라지지 않게
    img = Image.new("RGB", (1200, 630), BG)
    d = ImageDraw.Draw(img)
    y = 84
    fnt, lines, size = fit(d, head, "Bold", (76, 68, 60, 52, 46), 2)
    for line in lines:
        d.text((LEFT, y), line, font=fnt, fill=WHITE)
        y += int(size * 1.28)
    y += 22
    fnt, lines, size = fit(d, core, "SemiBold", (52, 46, 40), 2)
    for line in lines:
        d.text((LEFT, y), line, font=fnt, fill=LAVENDER)
        y += int(size * 1.34)
    if title and "논문 리뷰" not in title:
        y += 22
        fnt, lines, size = fit(d, title, "Regular", (28, 25, 22), 2)
        for line in lines:
            d.text((LEFT, y), line, font=fnt, fill=MUTED)
            y += int(size * 1.36)
    assert y <= 500, f"{slug}: 글자가 아래 구역과 겹친다 ({y})"
    d.line((LEFT, 512, 1120, 512), fill=LINE, width=2)
    logo = Image.open(ROOT / "assets/img/social-preview.png").convert("RGB").crop((180, 175, 460, 455))
    img.paste(logo.resize((84, 84), Image.LANCZOS), (LEFT - 6, 526))
    d.text((LEFT + 94, 550), "stellacustodis", font=font("SemiBold", 30), fill=WHITE)
    d.text((1120, 550), "어쩌다 인공지능", font=font("Medium", 28), fill=LAVENDER, anchor="ra")
    img.quantize(128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).save(OUT / f"{slug}.png", optimize=True)
    return slug


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    want = set(sys.argv[1:])
    jobs = [j for j in map(front, sorted((ROOT / "_posts").glob("*.md"))) if j[1] and (not want or j[0] in want)]
    with ProcessPoolExecutor(4) as pool:
        print(len(list(pool.map(make, jobs))), "장")
