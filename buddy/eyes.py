"""Map intermediate supervised ImageNet patch states to Qwen using classifier Jacobians."""
import io
import torch
from torch.nn.functional import normalize

MODEL = "facebook/deit-small-patch16-224"


def fit(source, target):
    x, y = normalize(source.float()), normalize(target.float())
    center = x.mean(0)
    # Thin factors keep the fit inside the span supported by the anchor pairs.
    qx, rx = torch.linalg.qr((x - center).T, mode="reduced")
    qy, ry = torch.linalg.qr((y - y.mean(0)).T, mode="reduced")
    u, s, vh = torch.linalg.svd(rx @ ry.T, full_matrices=False)
    keep = s > s.max() * 1e-5
    return center, qx @ u[:, keep], vh[keep] @ qy.T


class Eyes:
    def __init__(self, reader):
        from transformers import AutoImageProcessor, ViTForImageClassification
        self.model = ViTForImageClassification.from_pretrained(MODEL, attn_implementation="eager").eval()
        self.model.requires_grad_(False)
        self.processor = AutoImageProcessor.from_pretrained(MODEL, use_fast=False)
        self.layer = round(.73 * self.model.config.num_hidden_layers)
        pairs = {}
        for idx, aliases in self.model.config.id2label.items():
            for word in aliases.lower().split(","):
                word = word.strip()
                if word.isalpha() and word in reader.index and word not in pairs:
                    pairs[word] = int(idx)
                    break
        if len(pairs) < 12:
            raise ValueError("Too few shared ImageNet and Qwen anchors; load the full lens pack.")
        self.class_ids = list(pairs.values())
        self.target = reader.V[[reader.index[w] for w in pairs]].float().cpu()
        self.left = None

    @torch.no_grad()
    def states(self, pixels):
        vit = self.model.vit
        h = vit.embeddings(pixels)
        for block in vit.encoder.layer[:self.layer]:
            h = block(h)
            if isinstance(h, tuple):
                h = h[0]
        return h

    @torch.enable_grad()
    def calibrate(self, h):
        # A common additive perturbation across patch slots yields the summed
        # patch Jacobian. Leave CLS untouched; read its final classifier logits.
        delta = torch.zeros(h.shape[-1], requires_grad=True)
        z = torch.cat((h[:, :1], h[:, 1:] + delta), dim=1)
        for block in self.model.vit.encoder.layer[self.layer:]:
            z = block(z)
            if isinstance(z, tuple):
                z = z[0]
        scores = self.model.classifier(self.model.vit.layernorm(z)[:, 0])[0, self.class_ids]
        grads = []
        for batch in scores.split(8):
            rows = torch.autograd.grad(batch, delta, torch.eye(len(batch)),
                                       is_grads_batched=True, retain_graph=True)[0]
            grads.append(rows.detach())
        _, self.left, self.right = fit(torch.cat(grads), self.target)
        print(f"[eyes] fitted {len(scores)} class Jacobians at block {self.layer}", flush=True)

    def encode(self, image):
        pixels = self.processor(images=image, return_tensors="pt").pixel_values
        h = self.states(pixels)
        if self.left is None:
            self.calibrate(h)
            self.baseline = self.states(torch.zeros_like(pixels))[:, 1:].mean(1)
        patch = h[:, 1:].mean(1) - self.baseline
        return normalize((patch @ self.left) @ self.right)[0]


def decode(data):
    from PIL import Image
    with Image.open(io.BytesIO(data)) as im:
        if im.format != "JPEG" or im.size != (224, 224):
            raise ValueError("Expected one 224 × 224 JPEG.")
        return im.convert("RGB")
