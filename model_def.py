"""
!!! EDIT THIS FILE !!!
Replace DeepfakeCNN with the EXACT nn.Module class you used for training
(copy it from your project, e.g. src/model.py). A .pth state_dict only holds
weights, so the class must match layer-for-layer.

If your checkpoint is a whole pickled model (torch.save(model, ...)), you can
ignore this file. Alternatively point MODEL_CLASS="your_module:YourClass".
"""
import torch.nn as nn


class DeepfakeCNN(nn.Module):
    """Placeholder lightweight CNN for 128x128 input, 2 classes (fake, real)."""

    def __init__(self, num_classes: int = 2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 16 * 16, 128), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))
