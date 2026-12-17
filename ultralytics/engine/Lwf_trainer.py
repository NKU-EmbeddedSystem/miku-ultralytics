# LwF (Learning without Forgetting) trainer for YOLOv8/v11 domain adaptation
# Injects KL divergence distillation loss between old (teacher) and new (student) model

import torch

from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import DEFAULT_CFG, LOGGER
from ultralytics.utils.Lwf import distill_loss_v8
from ultralytics.utils.torch_utils import unwrap_model


class LwfDetectionTrainer(DetectionTrainer):

    def __init__(self, cfg=DEFAULT_CFG, overrides=None, _callbacks=None):
        super().__init__(cfg, overrides, _callbacks)
        self.old_model = None

    def _setup_train(self):
        super()._setup_train()
        if not self.args.Lwf_enable:
            return

        self._build_old_model()
        self._patch_model_loss()

    def _build_old_model(self):
        model = unwrap_model(self.model)
        device = next(model.parameters()).device
        nc = model.yaml.get("nc") if isinstance(model.yaml, dict) else model.nc

        old = DetectionModel(model.yaml, ch=3, nc=nc, verbose=False)
        ckpt = torch.load(self.args.Lwf_weights, map_location="cpu")
        csd = ckpt["model"].float().state_dict() if "model" in ckpt else ckpt
        old.load_state_dict(csd, strict=False)
        old.to(device).eval()

        for param in old.parameters():
            param.requires_grad_(False)

        self.old_model = old
        LOGGER.info(f"LwF: loaded teacher model from {self.args.Lwf_weights}")

    def _patch_model_loss(self):
        model = unwrap_model(self.model)
        original_loss = model.loss.__func__ if hasattr(model.loss, "__func__") else model.loss.__func__

        old_model = self.old_model
        lwf_lambda = self.args.Lwf_lambda
        lwf_temperature = self.args.Lwf_temperature

        def lwf_loss(self, batch, preds=None):
            if preds is None:
                preds = self.forward(batch["img"])

            loss, loss_items = original_loss(self, batch, preds)

            with torch.no_grad():
                old_out = old_model(batch["img"])
                old_scores = old_out[1]["scores"]

            new_scores = preds["scores"] if "scores" in preds else preds["one2many"]["scores"]
            d_loss = distill_loss_v8(new_scores, old_scores, self.nc, lwf_temperature)

            return loss + lwf_lambda * d_loss, loss_items

        import types
        model.loss = types.MethodType(lwf_loss, model)
        LOGGER.info(f"LwF: patched model loss with lambda={lwf_lambda}, temperature={lwf_temperature}")
