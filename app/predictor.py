"""Loads a trained checkpoint from models/ and predicts plant + disease for a PIL image."""
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models, transforms


def build_model(arch: str, num_classes: int) -> nn.Module:
    """Same architecture as in the notebook, without downloading pretrained weights."""
    m = models.get_model(arch, weights=None)
    if hasattr(m, "fc") and isinstance(m.fc, nn.Linear):
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    elif hasattr(m, "classifier"):
        if isinstance(m.classifier, nn.Linear):
            m.classifier = nn.Linear(m.classifier.in_features, num_classes)
        else:
            for j in reversed(range(len(m.classifier))):
                if isinstance(m.classifier[j], nn.Linear):
                    m.classifier[j] = nn.Linear(m.classifier[j].in_features, num_classes)
                    break
    elif hasattr(m, "heads"):
        m.heads.head = nn.Linear(m.heads.head.in_features, num_classes)
    return m


class Predictor:
    def __init__(self, checkpoint_path, device=None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(checkpoint_path, map_location="cpu")
        meta = ckpt["meta"]
        self.pairs = [(p["plant"], p["disease"]) for p in meta["pairs"]]
        self.plants = meta["plants"]
        self.model = build_model(meta["arch"], len(self.pairs))
        self.model.load_state_dict(ckpt["model"])
        self.model.to(self.device).eval()

        size = meta["img_size"]
        self.transform = transforms.Compose([
            transforms.Resize(int(size * 256 / 224)),
            transforms.CenterCrop(size),
            transforms.ToTensor(),
            transforms.Normalize(meta["mean"], meta["std"]),
        ])
        self.plant_of = torch.tensor([self.plants.index(p) for p, _ in self.pairs], device=self.device)
        self.info = {
            "file": Path(checkpoint_path).name,
            "trained_on": ckpt.get("trained_on", "unknown"),
            "epoch": ckpt.get("epoch"),
            "epochs_planned": ckpt.get("epochs_planned"),
            "val_acc": ckpt.get("val", {}).get("acc"),
            "device": str(self.device),
        }

    @torch.no_grad()
    def predict(self, image, topk=3):
        x = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        prob = self.model(x).float().softmax(1)[0]
        plant_prob = torch.zeros(len(self.plants), device=self.device).index_add_(0, self.plant_of, prob)
        top = prob.topk(min(topk, len(self.pairs)))
        best = top.indices[0].item()
        plant, disease = self.pairs[best]
        return {
            "plant": plant,
            "plant_confidence": round(plant_prob[self.plants.index(plant)].item(), 4),
            "disease": disease,
            "disease_confidence": round(prob[best].item(), 4),
            "is_healthy": disease.lower() == "healthy",
            "top": [{"plant": self.pairs[i][0], "disease": self.pairs[i][1], "confidence": round(v.item(), 4)}
                    for v, i in zip(top.values, top.indices)],
        }
