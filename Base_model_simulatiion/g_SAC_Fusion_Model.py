import torch
import torch.nn as nn
import os
from typing import Optional, Tuple, Union


class SAC(nn.Module):
    def __init__(self,
                 cnn_channels: int = 1,
                 gcn_input_dim: int = 224,
                 num_classes: int = 2,
                 dropout: float = 0.2,
                 cnn_backbone: Optional[nn.Module] = None,
                 gcn_backbone: Optional[nn.Module] = None):
        """
        Enhanced SAC model with configurable backbones and improved flexibility

        Args:
            cnn_channels: Input channels for CNN (1 for grayscale)
            gcn_input_dim: Dimension of GCN node features
            num_classes: Number of output classes
            dropout: Dropout probability
            cnn_backbone: Custom CNN backbone (default: IFNeXt)
            gcn_backbone: Custom GCN backbone (default: DualChannelGCN)
        """
        super().__init__()

        # Backbones
        self.ifnext = cnn_backbone if cnn_backbone else IFNeXt(in_channels=cnn_channels)
        self.gcn = gcn_backbone if gcn_backbone else DualChannelGCN(input_dim=gcn_input_dim)

        # Fusion
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Sequential(
            nn.Linear(4, 128),  # Expanded fusion layer
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )

    def forward(self,
                img: torch.Tensor,
                x: torch.Tensor,
                edge_index: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with enhanced features

        Args:
            img: Input image [B, C, H, W]
            x: Node features [N, D]
            edge_index: Graph connectivity [2, E]

        Returns:
            torch.Tensor: Class logits [B, num_classes]
        """
        img_feat = self.ifnext(img)
        graph_feat = self.gcn(x, edge_index)

        # Ensure matching batch dimensions
        if img_feat.dim() == 1:
            img_feat = img_feat.unsqueeze(0)
        if graph_feat.dim() == 1:
            graph_feat = graph_feat.unsqueeze(0)

        combined = torch.cat([img_feat, graph_feat], dim=1)
        return self.fc(self.dropout(combined))


def save_sac_model(model: nn.Module,
                   model_name: str = "sac_model",
                   version: Optional[int] = None,
                   base_dir: Optional[str] = None) -> str:
    """
    Save SAC model with version control

    Args:
        model: Trained model instance
        model_name: Base name for model file
        version: Optional version number
        base_dir: Custom base directory

    Returns:
        str: Path where model was saved
    """
    if base_dir is None:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        base_dir = os.path.join(os.path.dirname(script_dir), "models")

    os.makedirs(base_dir, exist_ok=True)

    filename = f"{model_name}_v{version}.pt" if version else f"{model_name}.pt"
    save_path = os.path.join(base_dir, filename)

    torch.save({
        'model_state_dict': model.state_dict(),
        'config': {
            'cnn_channels': model.ifnext.stages[0].in_channels,
            'gcn_input_dim': model.gcn.struct_gat.in_channels,
            'num_classes': model.fc[-1].out_features,
            'dropout': model.dropout.p
        }
    }, save_path)

    print(f"SAC model saved to {save_path}")
    return save_path


def load_sac_model(model_name: str = "sac_model",
                   version: Optional[int] = None,
                   base_dir: Optional[str] = None,
                   device: str = "cpu") -> SAC:
    """
    Load SAC model with configuration

    Args:
        model_name: Base name of model file
        version: Optional version number
        base_dir: Custom base directory
        device: Target device for loading

    Returns:
        SAC: Loaded model instance
    """
    if base_dir is None:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        base_dir = os.path.join(os.path.dirname(script_dir), "models")

    filename = f"{model_name}_v{version}.pt" if version else f"{model_name}.pt"
    load_path = os.path.join(base_dir, filename)

    if not os.path.exists(load_path):
        raise FileNotFoundError(f"No model found at {load_path}")

    checkpoint = torch.load(load_path, map_location=device)
    config = checkpoint['config']

    model = SAC(
        cnn_channels=config['cnn_channels'],
        gcn_input_dim=config['gcn_input_dim'],
        num_classes=config['num_classes'],
        dropout=config['dropout']
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)

    print(f"SAC model loaded from {load_path}")
    return model


if __name__ == "__main__":
    # Example usage
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Initialize model
    model = SAC(dropout=0.3).to(device)

    # Save model
    save_sac_model(model, version=1)

    # Load model
    loaded_model = load_sac_model(version=1, device=device)

    # Test inference
    dummy_img = torch.randn(1, 1, 224, 224).to(device)  # Batch of 1 grayscale image
    dummy_x = torch.randn(10, 224).to(device)  # 10 nodes with 224 features
    dummy_edge = torch.randint(0, 10, (2, 20)).to(device)  # 20 random edges

    with torch.no_grad():
        output = loaded_model(dummy_img, dummy_x, dummy_edge)
        print(f"Model output shape: {output.shape}")