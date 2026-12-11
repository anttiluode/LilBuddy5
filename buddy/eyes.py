"""One-frame CLIP to Qwen alignment using named text anchors."""
import io
import torch
from torch.nn.functional import normalize

MODEL = "openai/clip-vit-base-patch32"
ANCHORS = """person child man woman hand face eye hair shirt coat hat shoe glasses
dog cat horse cow sheep bird duck fish lion tiger bear rabbit elephant monkey
house window door wall floor roof room kitchen garden tree leaf flower grass
forest mountain river lake sea cloud sky snow sun moon beach stone sand field
car bicycle bus train plane boat road bridge wheel chair table sofa bed desk
lamp keyboard mouse screen computer phone camera radio book paper pencil clock
bottle cup mug bowl plate spoon fork knife bread apple banana orange cheese
guitar piano drum violin ball bag box towel mirror key hammer brush
dark bright red green blue black white yellow brown round long tall narrow""".split()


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
        from transformers import CLIPModel, CLIPProcessor
        self.model = CLIPModel.from_pretrained(MODEL).eval()
        self.processor = CLIPProcessor.from_pretrained(MODEL)
        words = [w for w in ANCHORS if w in reader.index]
        if len(words) < 12:
            raise ValueError("Vision requires the full Qwen lens pack.")
        with torch.inference_mode():
            inputs = self.processor(text=["a photo of " + w for w in words], padding=True, return_tensors="pt")
            src = self.model.text_projection(self.model.text_model(**inputs).pooler_output)
            self.center, self.left, self.right = fit(src, reader.V[[reader.index[w] for w in words]].cpu())

    @torch.inference_mode()
    def encode(self, image):
        pixels = self.processor(images=image, return_tensors="pt").pixel_values
        h = self.model.visual_projection(self.model.vision_model(pixel_values=pixels).pooler_output)
        return normalize(((normalize(h) - self.center) @ self.left) @ self.right)[0]


def decode(data):
    from PIL import Image
    with Image.open(io.BytesIO(data)) as im:
        if im.format != "JPEG" or im.size != (224, 224):
            raise ValueError("Expected one 224 × 224 JPEG.")
        return im.convert("RGB")
