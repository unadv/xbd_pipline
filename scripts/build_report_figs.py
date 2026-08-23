#!/usr/bin/env python3
"""为 0622 汇报构建配图:NeDS 效果(pre→post 三事件) + FLUX.2 等级对比。"""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
ROOT = Path("/media/csudxy504/zl/xbd_pipeline_v4")
FS = ROOT/"data_store/stage3/fewshot"
OUT = ROOT/"docs/assets/report_20260622"; OUT.mkdir(parents=True, exist_ok=True)
T = 240  # 缩略图边长
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"  # index=2 = 简体SC(含中英)

def load(p, size=T): return Image.open(p).convert("RGB").resize((size,size), Image.BICUBIC)
def font(sz=18):
    try: return ImageFont.truetype(FONT, sz, index=2)
    except: return ImageFont.load_default()

def grid(rows, col_titles, row_titles, title):
    pad = 8; TITLE_H = 34; COLTITLE_H = 28; left = 78
    top = TITLE_H + COLTITLE_H
    W = left + len(col_titles)*(T+pad) + pad
    H = top + len(rows)*(T+pad) + pad
    canvas = Image.new("RGB",(W,H),"white"); d = ImageDraw.Draw(canvas)
    d.text((pad, 7), title, fill="black", font=font(20))
    ftc = font(16)
    for j,ct in enumerate(col_titles):                      # 列标题:居中于各列
        x0 = left + j*(T+pad)
        w = d.textlength(ct, font=ftc)
        d.text((x0 + (T-w)/2, TITLE_H+5), ct, fill="black", font=ftc)
    ftr = font(17)
    for i,row in enumerate(rows):
        y = top + i*(T+pad)
        rw = d.textlength(row_titles[i], font=ftr)          # 行标题:左栏内居中
        d.text(((left-rw)/2, y + T//2 - 10), row_titles[i], fill="black", font=ftr)
        for j,img in enumerate(row):
            canvas.paste(img, (left + j*(T+pad), y))
    return canvas

# ---- 图1: NeDS 效果 真实灾前 -> 生成灾后 ----
neds = [
 ("santa-rosa-wildfire", "santa-rosa-wildfire_00000003_neds0008", "火灾"),
 ("hurricane-michael",   "hurricane-michael_00000000_neds0022",   "飓风"),
 ("palu-tsunami",        "palu-tsunami_00000064_neds0085",        "海啸"),
]
rows, rt = [], []
for ev, stem, label in neds:
    d = FS/ev/"synth_neds/images"
    rows.append([load(d/f"{stem}_pre_disaster.png"), load(d/f"{stem}_post_disaster.png")]); rt.append(label)
grid(rows, ["真实灾前影像", "NeDS 生成灾后"], rt,
     "NeDS 合成效果:真实灾前 → 生成灾后(三灾种)").save(OUT/"neds_effect.png")
print("saved neds_effect.png")

# ---- 图2: FLUX.2 等级对比 ----
fd = ROOT/"outputs/flux2_strong"
pre = load(ROOT/"data_store/stage3/xview2_E1_real_only/train/images/santa-rosa-wildfire_00000180_pre_disaster.png")
row = [pre,
       load(fd/"santa-rosa-wildfire_00000180__minor__ref__s1_post.png"),
       load(fd/"santa-rosa-wildfire_00000180__major__ref__s1_post.png"),
       load(fd/"santa-rosa-wildfire_00000180__destroyed__ref__s1_post.png")]
grid([row], ["真实 pre", "FLUX.2 minor", "FLUX.2 major", "FLUX.2 destroyed"], ["火灾"],
     "FLUX.2 zero-shot:同瓦片三个损毁等级输出几乎无差别(且均未损毁)").save(OUT/"flux2_levels.png")
print("saved flux2_levels.png")
