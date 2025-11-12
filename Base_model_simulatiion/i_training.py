from torch.utils.data import DataLoader, Dataset
from torch_geometric.data import Batch

class MalwareDataset(Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_path, graph = self.data[idx]
        img = cv2.imread(img_path, 0)
        img = torch.tensor(img, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        return img, graph

def collate_fn(batch):
    imgs = torch.cat([item[0] for item in batch])
    graphs = Batch.from_data_list([item[1] for item in batch])
    return imgs, graphs

# Initialize
train_loader = DataLoader(MalwareDataset(train_data), batch_size=16, shuffle=True, collate_fn=collate_fn)
val_loader = DataLoader(MalwareDataset(val_data), batch_size=16, collate_fn=collate_fn)
test_loader = DataLoader(MalwareDataset(test_data), batch_size=16, collate_fn=collate_fn)

device = torch.device('cuda')
model = SAC().to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.0005, weight_decay=0.05)
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda epoch: min(1.0, epoch / 10))  # Warmup

# Training
for epoch in range(40):
    model.train()
    for imgs, graphs in train_loader:
        imgs, graphs = imgs.to(device), graphs.to(device)
        optimizer.zero_grad()
        outputs = model(imgs, graphs.x, graphs.edge_index)
        loss = F.cross_entropy(outputs, graphs.y)
        loss.backward()
        optimizer.step()
    scheduler.step()
    print(f"Epoch {epoch}, Loss: {loss.item():.4f}")