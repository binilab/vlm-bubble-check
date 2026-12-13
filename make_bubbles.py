"""말풍선 밖으로 글자가 넘친 이미지와 넘치지 않은 이미지를 합성하고, 넘침 정답을 픽셀로 계산한다.

정답은 사람이 보고 정한 것이 아니라 글자 픽셀과 말풍선 안쪽 영역을 비교해 계산한다.
- clearance_px: 글자에서 말풍선 테두리 안쪽 경계까지 가장 가까운 거리(넘치지 않은 경우)
- protrusion_px: 글자가 말풍선 안쪽 경계를 넘어 들어간 가장 먼 거리(넘친 경우)
구간 경계가 흐려지는 경우(여유 2px 미만·6~12px, 넘친 거리 2px 미만·10~20px)는 만들지 않는다.
"""

import csv
import random
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy.ndimage import distance_transform_edt

FONT = "/usr/share/fonts/truetype/google-fonts/ofl/comicrelief/ComicRelief-Bold.ttf"
SIZE = 512
OUTLINE = 4
PER_BUCKET = 10

# 실제 작품 대사가 아니라 이 실험을 위해 새로 쓴 영어 대사다.
LINES = [
    "Wait... you knew about this the whole time?",
    "Don't touch that!",
    "I said I'm fine. Can we just go home now?",
    "This is the last time I'm covering for you, okay?",
    "Huh? Since when do you two know each other?",
    "Run!",
    "If we miss this train, we're stuck here until morning.",
    "You call that a plan? That's barely a sentence.",
    "I'm not crying. It's just the wind.",
    "Hold on, let me check the map one more time.",
    "Nobody leaves this room until we find the key.",
    "Seriously? You ate the whole cake by yourself?",
    "Thank you. I mean it.",
    "We have exactly three minutes before the guards come back.",
    "Why is everyone staring at me like that?",
    "Fine. You win this round.",
    "I didn't sign up for monsters when I joined this club!",
    "Keep your voice down, she's finally asleep.",
    "That's not what I meant and you know it.",
    "Okay, nobody panic.",
    "The door was locked from the inside. How did he get out?",
    "Are you still mad about yesterday?",
    "Give it back! That belongs to my grandmother!",
    "Let's just say I owe you one.",
    "I'll explain everything later, I promise. Just trust me for now.",
    "Who taught you to fight like that?",
    "Stop! You're going to break it!",
    "If this works, I'm buying dinner for everyone.",
    "Is it just me, or is it getting colder in here?",
    "You really came all this way just to say that?",
    "Not again...",
    "I've read this book a hundred times and I still cry at the end.",
    "Tell them I'll be there in five minutes.",
    "What do you mean the bridge is gone?",
    "Look out behind you!",
    "Some things are better left unsaid.",
    "I can't believe you remembered my birthday.",
    "Pack your bags. We leave at dawn.",
    "So this is where you've been hiding all week.",
    "Promise me you won't tell anyone about tonight.",
]

BUCKETS = {
    "fit_clear": lambda c, p: c >= 12,
    "fit_tight": lambda c, p: 2 <= c <= 6,
    "over_subtle": lambda c, p: 2 <= p <= 10,
    "over_clear": lambda c, p: p >= 20,
}


def wrap_by_pixels(text: str, font: ImageFont.FreeTypeFont, max_width: int) -> list[str]:
    words, lines, current = text.split(), [], ""
    for word in words:
        trial = f"{current} {word}".strip()
        if font.getlength(trial) <= max_width or not current:
            current = trial
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines


@lru_cache(maxsize=None)
def bubble_masks(a: int, b: int, tail_side: int):
    """말풍선 바깥 윤곽(outer), 테두리를 뺀 안쪽(inside), 경계까지의 거리 지도를 만든다."""
    cx, cy = SIZE // 2, 236
    outer = Image.new("L", (SIZE, SIZE), 0)
    draw = ImageDraw.Draw(outer)
    draw.ellipse((cx - a, cy - b, cx + a, cy + b), fill=255)
    base_x = cx + tail_side * a * 0.35
    tip = (cx + tail_side * a * 0.75, min(SIZE - 12, cy + b + 70))
    draw.polygon([(base_x - 26, cy + b * 0.8), (base_x + 26, cy + b * 0.8), tip], fill=255)
    inside = np.array(outer.filter(ImageFilter.MinFilter(OUTLINE * 2 + 1))) > 127
    # 안쪽 픽셀에서 경계까지 거리, 바깥 픽셀에서 안쪽까지 거리
    return np.array(outer) > 127, inside, distance_transform_edt(inside), distance_transform_edt(~inside)


def render(line: str, a: int, b: int, tail_side: int, font_size: int,
           wrap_ratio: float, dx: int, dy: int):
    outer, inside, to_outside, to_inside = bubble_masks(a, b, tail_side)
    font = ImageFont.truetype(FONT, font_size)
    lines = wrap_by_pixels(line.upper(), font, int(2 * a * wrap_ratio))
    ascent, descent = font.getmetrics()
    step = int((ascent + descent) * 1.05)
    text_layer = Image.new("L", (SIZE, SIZE), 0)
    draw = ImageDraw.Draw(text_layer)
    top = 236 + dy - step * len(lines) // 2
    # 글자가 이미지 밖으로 잘리면 넘침 정도를 잴 수 없으므로 버린다.
    if top < 4 or top + step * len(lines) > SIZE - 4:
        return None
    if any(abs(dx) + font.getlength(text) / 2 > SIZE // 2 - 4 for text in lines):
        return None
    for i, text in enumerate(lines):
        width = font.getlength(text)
        draw.text((SIZE // 2 + dx - width / 2, top + i * step), text, font=font, fill=255)
    text = np.array(text_layer) > 127
    if not text.any():
        return None
    if (text & ~inside).any():
        clearance, protrusion = 0.0, float(to_inside[text].max())
    else:
        clearance, protrusion = float(to_outside[text].min()), 0.0
    image = np.full((SIZE, SIZE), 255, np.uint8)
    image[outer] = 0
    image[inside] = 255
    image[text] = 0
    return Image.fromarray(image).convert("RGB"), clearance, protrusion, len(lines)


def main(out_dir: Path, seed: int = 7) -> None:
    rng = random.Random(seed)
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    order = [bucket for bucket in BUCKETS for _ in range(PER_BUCKET)]
    rng.shuffle(order)
    rows = []
    for index, (line, bucket) in enumerate(zip(LINES, order), start=1):
        for _ in range(20000):
            params = dict(
                a=rng.choice([150, 165, 180, 195]), b=rng.choice([100, 112, 125, 138]),
                tail_side=rng.choice([-1, 1]), font_size=rng.randint(18, 64),
                wrap_ratio=rng.uniform(0.45, 1.5), dx=rng.randint(-130, 130), dy=rng.randint(-90, 90),
            )
            result = render(line, **params)
            if result is None:
                continue
            image, clearance, protrusion, n_lines = result
            if BUCKETS[bucket](clearance, protrusion):
                break
        else:
            sys.exit(f"{index}번 이미지를 {bucket} 조건으로 만들지 못했습니다.")
        image_id = f"b{index:02d}"
        image.save(out_dir / "images" / f"{image_id}.png")
        rows.append({
            "id": image_id, "bucket": bucket, "overflow": int(bucket.startswith("over")),
            "clearance_px": round(clearance, 1), "protrusion_px": round(protrusion, 1),
            "font_size": params["font_size"], "lines": n_lines, "text": line,
        })
    with open(out_dir / "labels.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)}장 생성: {out_dir}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
