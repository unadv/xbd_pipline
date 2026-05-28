import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stages.stage2_inpaint.train_full import parse_args as parse_full_args
from stages.stage2_inpaint.train_full import train


def parse_args():
    args = parse_full_args()
    args.train_mode = "lora"
    return args


def main():
    args = parse_args()
    train(args)


if __name__ == "__main__":
    main()
