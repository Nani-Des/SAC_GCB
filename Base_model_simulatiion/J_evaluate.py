from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

def evaluate(loader):
    model.eval()
    y_true, y_pred, y_probs = [], [], []
    with torch.no_grad():
        for imgs, graphs in loader:
            imgs, graphs = imgs.to(device), graphs.to(device)
            outputs = model(imgs, graphs.x, graphs.edge_index)
            y_true.extend(graphs.y.cpu().numpy())
            y_pred.extend(torch.argmax(outputs, dim=1).cpu().numpy())
            y_probs.extend(torch.softmax(outputs, dim=1)[:,1].cpu().numpy())  # Malware class probability

    # Calculate metrics
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    auc = roc_auc_score(y_true, y_probs)
    cm = confusion_matrix(y_true, y_pred)

    return {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1,
        "AUC": auc,
        "Confusion Matrix": cm
    }

# Evaluate on test set
test_metrics = evaluate(test_loader)
for metric, value in test_metrics.items():
    if metric != "Confusion Matrix":
        print(f"{metric}: {value:.4f}")
    else:
        print(f"{metric}:\n{value}")