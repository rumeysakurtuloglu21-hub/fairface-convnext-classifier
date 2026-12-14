# FairFace Race Classification with ConvNeXt-Tiny

A PyTorch transfer learning and fine-tuning pipeline to classify facial images into 7 race categories using the **FairFace** dataset and a pretrained **ConvNeXt-Tiny** backbone.

## Model Weights
Pretrained weights (`best_convnext_fairface.pt`) and class configuration are hosted on Hugging Face Hub:
[rumeysakurtuloglu/convnext-tiny-fairface-race](https://huggingface.co/rumeysakurtuloglu/convnext-tiny-fairface-race)

## Quick Inference Usage
```python
import json
import torch
import torchvision
from torch import nn
from PIL import Image
from huggingface_hub import hf_hub_download

device = "cuda" if torch.cuda.is_available() else "cpu"
repo_id = "rumeysakurtuloglu/convnext-tiny-fairface-race"

weights_path = hf_hub_download(repo_id=repo_id, filename="best_convnext_fairface.pt")
config_path = hf_hub_download(repo_id=repo_id, filename="config.json")

with open(config_path) as f:
    config = json.load(f)

weights = torchvision.models.ConvNeXt_Tiny_Weights.DEFAULT
val_transforms = weights.transforms()

model = torchvision.models.convnext_tiny(weights=None)
model.classifier[2] = nn.Sequential(
    nn.Dropout(p=0.35),
    nn.Linear(768, config["num_classes"])
)
model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
model.to(device).eval()

image = Image.open("sample_face.jpg").convert("RGB")
input_tensor = val_transforms(image).unsqueeze(0).to(device)

with torch.inference_mode():
    probs = torch.softmax(model(input_tensor), dim=1)[0]
    pred_idx = probs.argmax().item()

print(f"Prediction: {config['class_names'][pred_idx]} ({probs[pred_idx]:.3f})")