"""把 Markdown 导出为自包含 HTML：本地图片压缩后以 base64 内嵌，单文件可转发，浏览器直接打开。

用法：
  python scripts/export_md_selfcontained.py docs/组会汇报_20260608.md [--max-width 1400] [--quality 85]
"""
import argparse
import base64
import io
import re
from pathlib import Path

import markdown
from PIL import Image


def encode_image(path: Path, max_width: int, quality: int) -> str:
    img = Image.open(path).convert("RGB")
    if img.width > max_width:
        h = round(img.height * max_width / img.width)
        img = img.resize((max_width, h), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality, optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode()
    return f"data:image/jpeg;base64,{b64}"


CSS = """
<style>
body{max-width:900px;margin:32px auto;padding:0 20px;
 font-family:-apple-system,"Segoe UI","Microsoft YaHei",sans-serif;line-height:1.7;color:#222;}
h1{font-size:1.7em;border-bottom:2px solid #ddd;padding-bottom:.3em;}
h2{font-size:1.35em;margin-top:1.6em;border-bottom:1px solid #eee;padding-bottom:.2em;}
h3{font-size:1.1em;margin-top:1.3em;}
img{max-width:100%;height:auto;display:block;margin:1em auto;border:1px solid #eee;}
table{border-collapse:collapse;margin:1em 0;font-size:.92em;}
th,td{border:1px solid #ccc;padding:5px 10px;text-align:left;}
th{background:#f5f5f5;}
code{background:#f4f4f4;padding:1px 5px;border-radius:3px;}
blockquote{color:#666;border-left:4px solid #ddd;margin:1em 0;padding:.2em 1em;}
</style>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("md")
    ap.add_argument("--max-width", type=int, default=1400)
    ap.add_argument("--quality", type=int, default=85)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    md_path = Path(args.md).resolve()
    base = md_path.parent
    text = md_path.read_text(encoding="utf-8")

    n_ok = n_miss = 0
    for rel in sorted(set(re.findall(r"\(([^)]+\.png)\)", text))):
        img_path = (base / rel).resolve()
        if img_path.exists():
            text = text.replace(f"({rel})", f"({encode_image(img_path, args.max_width, args.quality)})")
            n_ok += 1
        else:
            n_miss += 1
            print(f"  ! 图片缺失: {rel}")

    body = markdown.markdown(text, extensions=["tables", "fenced_code"])
    html = f"<!DOCTYPE html><html lang='zh'><head><meta charset='utf-8'>{CSS}</head><body>{body}</body></html>"

    out = Path(args.out) if args.out else md_path.with_suffix(".html")
    out.write_text(html, encoding="utf-8")
    size_mb = out.stat().st_size / 1e6
    print(f"已导出: {out}")
    print(f"内嵌图片: {n_ok} 张 (缺失 {n_miss})，文件大小: {size_mb:.1f} MB")


if __name__ == "__main__":
    main()
