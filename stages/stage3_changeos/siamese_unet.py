"""Siamese-UNet 下游模型(DisasterGAN / xView2 1st-place 风格的弱 baseline)。

与 ChangeOS 的关键区别(刻意做"更弱"以检验"baseline 太强"假设):
  - 全权重共享 encoder + decoder(纯 Siamese),非 ChangeOS 的 partial-Siamese + 双 task-aware neck;
  - damage = concat(pre_feat, post_feat) 直接分类，**不引入 deep object feature**(ChangeOS 的核心增益);
  - 无 object-based post-processing(纯 pixel-level)。
接口与 ChangeOS 对齐：训练返回 loss_dict；推理返回 ChangeDetectionModelOutput，
可直接复用 train.py / xView2StandardEval / eval_xview2.py。
"""
import enum
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
VENDOR = ROOT / "vendor" / "torchange"
if str(VENDOR) not in sys.path:
    sys.path.insert(0, str(VENDOR))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if not hasattr(enum, "StrEnum"):
    class _S(str, enum.Enum):
        pass
    enum.StrEnum = _S

import ever as er
import ever.module as M
import ever.module.loss as L
import torchange as tc


@er.registry.MODEL.register(verbose=False)
class SiameseUNet(er.ERModule):
    def __init__(self, config):
        super().__init__(config)
        self.encoder = er.registry.MODEL[self.config.encoder.type](self.config.encoder.params)
        c = self.config.decoder
        # 共享 neck（FPN + 对称解码器），pre/post 用同一套权重
        self.neck = nn.Sequential(
            M.FPN(list(c.in_channels_list), c.out_channels, M.fpn.conv_bn_block),
            M.AssymetricDecoder(c.out_channels, c.out_channels),
        )
        oc = c.out_channels
        # localization：仅用 pre 特征
        self.loc_cls = M.ConvUpsampling(oc, 1, 4.0, 1)
        # damage：concat(pre, post) → 先 1x1 降维 → 上采样分类（不传 loc 特征）
        self.dam_reduce = nn.Sequential(
            nn.Conv2d(2 * oc, oc, 1), nn.BatchNorm2d(oc), nn.ReLU(True)
        )
        self.dam_cls = M.ConvUpsampling(oc, 5, 4.0, 1)

    def forward(self, x, y=None):
        pre, post = x[:, :3], x[:, 3:]
        feat_p = self.neck(self.encoder(pre))
        feat_q = self.neck(self.encoder(post))
        loc_logit = self.loc_cls(feat_p)
        dam_logit = self.dam_cls(self.dam_reduce(torch.cat([feat_p, feat_q], dim=1)))

        if self.training:
            gt_t1 = (y["masks"][0] > 0).to(torch.float32)
            gt_c = y["masks"][-1].to(torch.int64)
            return dict(
                loc_bce_loss=L.binary_cross_entropy_with_logits(loc_logit, gt_t1),
                loc_tver_loss=L.tversky_loss_with_logits(loc_logit, gt_t1, alpha=0.9, beta=0.1, gamma=1.0),
                dam_ce_loss=F.cross_entropy(dam_logit, gt_c, ignore_index=255),
            )

        return tc.ChangeDetectionModelOutput(
            change_prediction=dam_logit.softmax(dim=1),
            t1_semantic_prediction=loc_logit.sigmoid(),
        )

    def custom_param_groups(self):
        groups = list(self.encoder.custom_param_groups()) if hasattr(self.encoder, "custom_param_groups") else [{"params": self.encoder.parameters()}]
        groups += [{"params": self.neck.parameters()}, {"params": self.loc_cls.parameters()},
                   {"params": self.dam_reduce.parameters()}, {"params": self.dam_cls.parameters()}]
        return groups

    def set_default_config(self):
        self.config.update(dict(encoder=None, decoder=dict(in_channels_list=(256, 512, 1024, 2048), out_channels=256)))
