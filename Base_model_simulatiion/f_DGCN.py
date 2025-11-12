import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, global_max_pool
import os
from typing import Optional, Tuple


class DualChannelGCN(nn.Module):
    def __init__(self,
                 input_dim: int = 224,
                 hidden_dim: int = 128,
                 heads: int = 8,
                 num_classes: int = 2,
                 dropout: float = 0.2):
        """
        Enhanced Dual-Channel GCN with configurable parameters

        Args:
            input_dim: Dimension of input node features
            hidden_dim: Hidden dimension size
            heads: Number of attention heads (structural channel)
            num_classes: Number of output classes
            dropout: Dropout probability
        """
        super().__init__()

        # Structural Channel (Multi-head GAT)
        self.struct_gat = GATConv(
            input_dim, hidden_dim,
            heads=heads,
            dropout=dropout,
            concat=False  # Average heads instead of concatenating
        )

        # Semantic Channel (Message Passing)
        self.semantic_conv1 = GATConv(
            input_dim, hidden_dim,
            dropout=dropout
        )
        self.semantic_conv2 = GATConv(
            hidden_dim, hidden_dim,
            dropout=dropout
        )

        # Regularization
        self.dropout = nn.Dropout(dropout)
        self.bn_struct = nn.BatchNorm1d(hidden_dim)
        self.bn_semantic = nn.BatchNorm1d(hidden_dim)

        # Classifier
        self.fc = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with enhanced features

        Args:
            x: Node features [num_nodes, input_dim]
            edge_index: Graph connectivity [2, num_edges]

        Returns:
            torch.Tensor: Class logits [batch_size, num_classes]
        """
        # Structural Features
        h_struct = self.struct_gat(x, edge_index)
        h_struct = self.bn_struct(h_struct)
        h_struct = global_max_pool(h_struct, batch=None)

        # Semantic Features
        h_semantic = F.gelu(self.semantic_conv1(x, edge_index))
        h_semantic = self.dropout(h_semantic)
        h_semantic = F.gelu(self.semantic_conv2(h_semantic, edge_index))
        h_semantic = self.bn_semantic(h_semantic)
        h_semantic = global_max_pool(h_semantic, batch=None)

        # Combine features
        h_combined = torch.cat([h_struct, h_semantic], dim=1)
        return self.fc(h_combined)


def save_gcn_model(model: nn.Module,
                   model_name: str = "dual_channel_gcn",
                   version: Optional[int] = None,
                   base_dir: Optional[str] = None) -> str:
    """
    Save GCN model with version control

    Args:
        model: Trained model instance
        model_name: Base name for model file
        version: Optional version number
        base_dir: Custom base directory (defaults to project_root/models)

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
            'input_dim': model.struct_gat.in_channels,
            'hidden_dim': model.struct_gat.out_channels,
            'heads': model.struct_gat.heads,
            'num_classes': model.fc[-1].out_features,
            'dropout': model.dropout.p
        }
    }, save_path)

    print(f"Model saved to {save_path}")
    return save_path


def load_gcn_model(model_name: str = "dual_channel_gcn",
                   version: Optional[int] = None,
                   base_dir: Optional[str] = None,
                   device: str = "cpu") -> DualChannelGCN:
    """
    Load GCN model with configuration

    Args:
        model_name: Base name of model file
        version: Optional version number
        base_dir: Custom base directory
        device: Target device for loading

    Returns:
        DualChannelGCN: Loaded model instance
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

    model = DualChannelGCN(
        input_dim=config['input_dim'],
        hidden_dim=config['hidden_dim'],
        heads=config['heads'],
        num_classes=config['num_classes'],
        dropout=config['dropout']
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)

    print(f"Model loaded from {load_path}")
    return model


if __name__ == "__main__":
    # Example usage
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Initialize model
    model = DualChannelGCN(dropout=0.3).to(device)

    # Save model
    save_gcn_model(model, version=1)

    # Load model
    loaded_model = load_gcn_model(version=1, device=device)

    # Test inference
    dummy_x = torch.randn(10, 224).to(device)  # 10 nodes with 224 features
    dummy_edge = torch.randint(0, 10, (2, 20)).to(device)  # 20 random edges

    with torch.no_grad():
        output = loaded_model(dummy_x, dummy_edge)
        print(f"Model output shape: {output.shape}")