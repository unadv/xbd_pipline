import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def parse_args():
    parser = argparse.ArgumentParser(description="Plot scalar curves from TensorBoard event files.")
    parser.add_argument("--log_dir", required=True, help="Directory containing TensorBoard event files.")
    parser.add_argument("--tag", default="loss", help="Scalar tag to plot, for example loss or lr.")
    parser.add_argument("--output_dir", required=True, help="Directory for CSV and PNG outputs.")
    parser.add_argument("--name", default=None, help="Output filename stem. Defaults to tag name.")
    parser.add_argument("--smooth", type=int, default=50, help="Moving-average window; 1 disables smoothing.")
    return parser.parse_args()


def collect_scalars(log_dir: Path, tag: str):
    points = []
    for event_file in sorted(log_dir.rglob("events.out.tfevents*")):
        accumulator = EventAccumulator(str(event_file), size_guidance={"scalars": 0})
        accumulator.Reload()
        if tag not in accumulator.Tags().get("scalars", []):
            continue
        for event in accumulator.Scalars(tag):
            points.append(
                {
                    "wall_time": float(event.wall_time),
                    "step": int(event.step),
                    "value": float(event.value),
                    "event_file": str(event_file),
                }
            )
    points.sort(key=lambda row: (row["step"], row["wall_time"]))
    deduped = {}
    for row in points:
        deduped[row["step"]] = row
    return [deduped[step] for step in sorted(deduped)]


def moving_average(values, window: int):
    if window <= 1:
        return values
    out = []
    acc = 0.0
    queue = []
    for value in values:
        queue.append(value)
        acc += value
        if len(queue) > window:
            acc -= queue.pop(0)
        out.append(acc / len(queue))
    return out


def main():
    args = parse_args()
    log_dir = Path(args.log_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = args.name or args.tag.replace("/", "_")

    rows = collect_scalars(log_dir, args.tag)
    if not rows:
        raise SystemExit(f"no scalar tag '{args.tag}' found under {log_dir}")

    csv_path = output_dir / f"{stem}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["step", "value", "wall_time", "event_file"])
        writer.writeheader()
        writer.writerows(rows)

    steps = [row["step"] for row in rows]
    values = [row["value"] for row in rows]
    smooth_values = moving_average(values, args.smooth)

    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=160)
    ax.plot(steps, values, color="#9aa4b2", linewidth=0.7, alpha=0.35, label=args.tag)
    if args.smooth > 1:
        ax.plot(steps, smooth_values, color="#1f77b4", linewidth=1.8, label=f"{args.tag} ma{args.smooth}")
    ax.set_xlabel("optimizer step")
    ax.set_ylabel(args.tag)
    ax.set_title(f"TensorBoard scalar: {args.tag}")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    png_path = output_dir / f"{stem}.png"
    fig.savefig(png_path)

    print(f"rows={len(rows)}")
    print(f"wrote {csv_path}")
    print(f"wrote {png_path}")


if __name__ == "__main__":
    main()
