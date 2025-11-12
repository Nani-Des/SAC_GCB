import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, global_max_pool
import os


class IFNeXt(nn.Module):
    def __init__(self):
        super().__init__()
        self.stages = nn.Sequential(
            nn.Conv2d(1, 96, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm2d(96),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(96, 192, kernel_size=3, padding=1),
            nn.BatchNorm2d(192),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1)
        )
        self.classifier = nn.Linear(192, 2)

    def forward(self, x):
        x = self.stages(x).flatten(1)
        return self.classifier(x)


class DualChannelGCN(nn.Module):
    def __init__(self):
        super().__init__()
        self.gat = GATConv(224, 128, heads=4)
        self.conv1 = GATConv(224, 128)
        self.conv2 = GATConv(128, 128)
        self.fc = nn.Linear(256, 2)

    def forward(self, x, edge_index):
        h_struct = self.gat(x, edge_index)
        h_semantic = F.gelu(self.conv1(x, edge_index))
        h_semantic = F.gelu(self.conv2(h_semantic, edge_index))
        h_combined = torch.cat([
            global_max_pool(h_struct, batch=None),
            global_max_pool(h_semantic, batch=None)
        ], dim=1)
        return self.fc(h_combined)


class SAC(nn.Module):
    def __init__(self):
        super().__init__()
        self.ifnext = IFNeXt()
        self.gcn = DualChannelGCN()
        self.fc = nn.Linear(4, 2)

    def forward(self, img, x, edge_index):
        img_feat = self.ifnext(img)
        graph_feat = self.gcn(x, edge_index)
        return self.fc(torch.cat([img_feat, graph_feat], dim=1))


def save_model(model, model_name):
    """Save model to project's models directory"""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    models_dir = os.path.join(project_root, "models")
    os.makedirs(models_dir, exist_ok=True)

    model_path = os.path.join(models_dir, f"{model_name}.pt")
    torch.save(model.state_dict(), model_path)
    print(f"Model saved to {model_path}")


def load_model(model_class, model_name):
    """Load model from project's models directory"""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    model_path = os.path.join(project_root, "models", f"{model_name}.pt")

    model = model_class()
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path))
        print(f"Model loaded from {model_path}")
    else:
        print(f"No saved model found at {model_path}, created new instance")
    return model


if __name__ == "__main__":
    # Example usage
    sac_model = SAC()

    # Save the model
    save_model(sac_model, "sac_fusion_model")

    # Later load the model
    loaded_model = load_model(SAC, "sac_fusion_model")

    # Test with dummy data
    dummy_img = torch.randn(1, 1, 224, 224)  # Batch of 1 grayscale image
    dummy_x = torch.randn(10, 224)  # 10 nodes with 224 features
    dummy_edge = torch.randint(0, 10, (2, 20))  # 20 random edges

    output = loaded_model(dummy_img, dummy_x, dummy_edge)
    print(f"Model output shape: {output.shape}")