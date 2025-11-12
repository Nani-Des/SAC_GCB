import torch
import torch.nn as nn
import os


class InvertedBottleneck(nn.Module):
    def __init__(self, in_channels, out_channels, expansion=4):
        super().__init__()
        hidden_dim = in_channels * expansion
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, 1),  # Pointwise
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, 7, padding=3, groups=hidden_dim),  # Depthwise
            nn.GELU(),
            nn.Conv2d(hidden_dim, out_channels, 1),  # Pointwise
            nn.BatchNorm2d(out_channels)
        )
        self.shortcut = nn.Sequential() if in_channels == out_channels else \
            nn.Conv2d(in_channels, out_channels, 1)

    def forward(self, x):
        return self.conv(x) + self.shortcut(x)


class IFNeXt(nn.Module):
    def __init__(self, in_channels=1, num_classes=2):
        super().__init__()
        self.stages = nn.Sequential(
            nn.Conv2d(in_channels, 96, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm2d(96),
            InvertedBottleneck(96, 192),
            nn.MaxPool2d(2),
            InvertedBottleneck(192, 384),
            nn.MaxPool2d(2),
            InvertedBottleneck(384, 768),
            nn.AdaptiveAvgPool2d(1)
        )
        self.classifier = nn.Linear(768, num_classes)

    def forward(self, x):
        x = self.stages(x).flatten(1)
        return self.classifier(x)


def save_ifnext_model(model, model_name="ifnext_model", version=None):
    """Save IFNeXt model with versioning support"""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    models_dir = os.path.join(project_root, "models")
    os.makedirs(models_dir, exist_ok=True)

    if version:
        model_name = f"{model_name}_v{version}"
    model_path = os.path.join(models_dir, f"{model_name}.pt")

    torch.save({
        'model_state_dict': model.state_dict(),
        'config': {
            'in_channels': model.stages[0].in_channels,
            'num_classes': model.classifier.out_features
        }
    }, model_path)
    print(f"IFNeXt model saved to {model_path}")


def load_ifnext_model(model_name="ifnext_model", version=None):
    """Load IFNeXt model with configuration"""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)

    if version:
        model_name = f"{model_name}_v{version}"
    model_path = os.path.join(project_root, "models", f"{model_name}.pt")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"No model found at {model_path}")

    checkpoint = torch.load(model_path)
    model = IFNeXt(
        in_channels=checkpoint['config']['in_channels'],
        num_classes=checkpoint['config']['num_classes']
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"IFNeXt model loaded from {model_path}")
    return model


if __name__ == "__main__":
    # Example usage
    model = IFNeXt()

    # Save with versioning
    save_ifnext_model(model, version=1)

    # Load the model
    loaded_model = load_ifnext_model(version=1)

    # Test inference
    dummy_input = torch.randn(1, 1, 224, 224)  # Batch of 1 grayscale image
    output = loaded_model(dummy_input)
    print(f"Model output shape: {output.shape}")