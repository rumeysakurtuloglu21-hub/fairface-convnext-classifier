# FairFace Race Classification with ConvNeXt-Tiny

A deep learning project that uses **Transfer Learning and Fine-Tuning** with a pretrained **ConvNeXt-Tiny** architecture to classify facial images into seven race categories using the FairFace dataset.

The project is implemented with PyTorch and focuses on improving generalization through selective fine-tuning, data augmentation, and regularization techniques.

## 1. Project Overview

The goal of this project is to develop a facial image classification model capable of predicting one of seven predefined race categories.

**Key Features:**
- Transfer Learning with pretrained ConvNeXt-Tiny
- Selective layer unfreezing and fine-tuning
- Balanced dataset sampling
- Data augmentation to reduce overfitting
- Differential learning rates
- Validation-based model checkpointing
- Hugging Face Hub model deployment

## 2. Dataset

**Dataset:** [FairFace](https://huggingface.co/datasets/ghaluaalatoum/fairface)

The dataset was sampled to create a balanced subset containing seven classes.

### Class Categories

1. Black
2. East Asian
3. Indian
4. Latino_Hispanic
5. Middle Eastern
6. Southeast Asian
7. White

### Dataset Distribution

| Dataset Split | Images per Class | Total Images |
|---|---:|---:|
| Training | 3,000 | 21,000 |
| Validation | 500 | 3,500 |
| **Total** | **3,500** | **24,500** |

Each class has an equal number of samples to reduce class imbalance during training.

## 3. Model Architecture

**Backbone:** ConvNeXt-Tiny (Pretrained)

ConvNeXt-Tiny was selected as the feature extraction backbone due to its modern convolutional architecture and strong image classification capabilities.

### Fine-Tuning Strategy

Initial experiments revealed signs of overfitting after the second epoch, with training accuracy reaching 91.3% while validation loss increased to 1.29.

To improve generalization, a selective fine-tuning strategy was implemented.

- Early feature blocks (`features[:5]`) were frozen.
- Upper feature blocks (`features[5:]`) were unfrozen.
- The original classification head was replaced with a custom classification head.

### Custom Classification Head

```python
nn.Sequential(
    nn.Dropout(p=0.35),
    nn.Linear(768, 7)
)
```

This architecture helps adapt the pretrained backbone to the seven-class classification task while reducing overfitting.

## 4. Overfitting Prevention Strategies

Several techniques were applied to improve model generalization.

### 4.1 Data Augmentation

The following transformations were applied exclusively to the training dataset:

- RandomResizedCrop
- RandomHorizontalFlip
- RandomRotation (10°)
- ColorJitter

Validation images were kept deterministic to ensure consistent evaluation.

### 4.2 Regularization

**Loss Function: CrossEntropyLoss**

```python
nn.CrossEntropyLoss(label_smoothing=0.1)
```

Label smoothing was used to reduce overconfident predictions.

**Optimizer: AdamW**

- Weight Decay: `1e-2`
- Backbone Learning Rate: `2e-5`
- Classifier Learning Rate: `1e-4`

Differential learning rates allow the pretrained backbone to update more gradually while the newly initialized classification head learns faster.

### 4.3 Learning Rate Scheduling

`ReduceLROnPlateau` was used to reduce the learning rate when validation performance stopped improving.

### 4.4 Model Checkpointing

The model checkpoint (`best_convnext_fairface.pt`) was saved whenever validation loss improved.

This ensures that the best-performing model on the validation set is preserved.

## 5. Project Structure

```text
fairface-convnext-classifier/
│
├── fairface_convnext.ipynb
│   └── Data loading, preprocessing, training,
│       evaluation and inference
│
├── requirements.txt
│   └── Project dependencies
│
├── .gitignore
│   └── Excludes large model checkpoint files
│
└── README.md
    └── Project documentation
```

## 6. Pretrained Model Weights

The trained model weights and class configuration are hosted on Hugging Face Hub.

**Hugging Face Repository:**

[rumeysakurtuloglu/convnext-tiny-fairface-race](https://huggingface.co/rumeysakurtuloglu/convnext-tiny-fairface-race)

Repository contents:

- `best_convnext_fairface.pt` – Trained model weights
- `config.json` – Model configuration and class mappings

## 7. Installation

Clone the repository:

```bash
git clone https://github.com/rumeysakurtuloglu21-hub/fairface-convnext-classifier.git

cd fairface-convnext-classifier
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## 8. Quick Inference

The trained model can be downloaded directly from Hugging Face Hub and used for inference.

```python
import json
import torch
import torchvision

from torch import nn
from PIL import Image
from huggingface_hub import hf_hub_download

# Device configuration
device = "cuda" if torch.cuda.is_available() else "cpu"

# Hugging Face repository
repo_id = "rumeysakurtuloglu/convnext-tiny-fairface-race"

# Download model files
weights_path = hf_hub_download(
    repo_id=repo_id,
    filename="best_convnext_fairface.pt"
)

config_path = hf_hub_download(
    repo_id=repo_id,
    filename="config.json"
)

# Load class configuration
with open(config_path, "r") as f:
    config = json.load(f)

# Load pretrained model architecture
weights = torchvision.models.ConvNeXt_Tiny_Weights.DEFAULT
val_transforms = weights.transforms()

model = torchvision.models.convnext_tiny(weights=None)

# Replace classification head
model.classifier[2] = nn.Sequential(
    nn.Dropout(p=0.35),
    nn.Linear(768, config["num_classes"])
)

# Load trained weights
model.load_state_dict(
    torch.load(
        weights_path,
        map_location=device,
        weights_only=True
    )
)

model.to(device)
model.eval()

# Load and preprocess image
image = Image.open("sample_face.jpg").convert("RGB")

input_tensor = val_transforms(image).unsqueeze(0).to(device)

# Perform inference
with torch.inference_mode():
    outputs = model(input_tensor)
    probs = torch.softmax(outputs, dim=1)[0]

    pred_idx = probs.argmax().item()

# Display prediction
predicted_class = config["class_names"][pred_idx]
confidence = probs[pred_idx].item()

print(f"Prediction: {predicted_class}")
print(f"Confidence: {confidence:.3f}")
```

## 9. Technologies Used

- **Programming Language:** Python
- **Deep Learning Framework:** PyTorch
- **Model Architecture:** ConvNeXt-Tiny
- **Computer Vision:** Torchvision, PIL
- **Dataset:** FairFace
- **Model Hosting:** Hugging Face Hub
- **Development Environment:** Jupyter Notebook / Google Colab

## 10. Future Improvements

Potential improvements for future experiments include:

- Detailed per-class performance analysis
- Confusion matrix visualization
- Precision, Recall and F1-score evaluation
- Grad-CAM visualizations for model interpretability
- Hyperparameter optimization
- Testing generalization on additional datasets

---

**Disclaimer:** This project is developed for educational and research purposes. Race classification from facial images is an inherently sensitive and socially consequential task. Model predictions are statistical estimates, not reliable determinations of a person's race or ethnicity. The model should not be used for profiling, identification, or consequential decisions.