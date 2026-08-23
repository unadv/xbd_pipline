import sys
import enum
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
VENDOR_TORCHANGE = ROOT / "vendor" / "torchange"
if str(VENDOR_TORCHANGE) not in sys.path:
    sys.path.insert(0, str(VENDOR_TORCHANGE))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if not hasattr(enum, "StrEnum"):
    class _CompatStrEnum(str, enum.Enum):
        pass
    enum.StrEnum = _CompatStrEnum

import ever as er
from ever.trainer import get_default_parser
from ever.trainer import TRAINER
from ever.trainer.trainer import Trainer
from ever.core.launcher import Launcher
import torchange.models.changeos  # noqa: F401
import torchange.data.xView2  # noqa: F401
from torchange.metrics.xview2 import xView2StandardEval
import stages.stage3_changeos.xbd_binary_damage  # noqa: F401
import stages.stage3_changeos.xview2_cutmix  # noqa: F401
import stages.stage3_changeos.siamese_unet  # noqa: F401


class LocalTrainer(Trainer):
    """Single-process trainer for Windows/local GPU runs."""

    def build_launcher(self, model_fn=None, optimizer_fn=None, lr_fn=None):
        kwargs = dict(
            model_dir=self.args.model_dir,
            mixed_precision=self.args.mixed_precision,
            model=self.make_model(model_fn=model_fn).to(self.device),
        )
        kwargs.update(
            self.make_lr_optimizer(
                kwargs["model"].custom_param_groups(),
                lr_fn=lr_fn,
                optimizer_fn=optimizer_fn,
            )
        )
        return dict(config=self.config, launcher=Launcher(**kwargs))


def main():
    torch.set_float32_matmul_precision("high")
    er.registry.register_all()
    TRAINER["local"] = LocalTrainer

    parser = get_default_parser()
    parser.add_argument("--seed", type=int, default=2333)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--val_dataset_dir", type=str, default="")
    parser.add_argument("--eval_epoch_interval", type=int, default=10)
    parser.add_argument("--eval_inference_mode", type=str, default="object", choices=["object", "pixel"])

    trainer, args = er.trainer.get_trainer(parser=parser, return_args=True)
    er.seed_torch(args.seed, deterministic=args.deterministic)

    if args.val_dataset_dir:
        # Note: --eval_inference_mode is kept for CLI back-compat but not passed
        # to xView2StandardEval (current torchange API does not accept it).
        evaluator = xView2StandardEval(
            dataset_dir=args.val_dataset_dir,
            epoch_interval=args.eval_epoch_interval,
        )
        trainer.register_callback(evaluator)

    trainer.run()


if __name__ == "__main__":
    main()
