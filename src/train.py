import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from logger import ExperimentLogger
from analysis import NeuronAnalyzer, PerformanceMonitor
from model import CustomObjectDetectionModel

def train_epoch(model, dataloader, optimizer, bbox_criterion, class_criterion, device):
    model.train()
    total_loss = 0
    for batch_x, batch_bbox, batch_classes in dataloader:
        batch_x = batch_x.to(device)
        batch_bbox = batch_bbox.to(device)
        batch_classes = batch_classes.to(device)

        optimizer.zero_grad()
        pred_bbox, pred_classes = model(batch_x)

        bbox_loss = bbox_criterion(pred_bbox, batch_bbox)
        class_loss = class_criterion(pred_classes, batch_classes)
        loss = bbox_loss + class_loss

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(dataloader)

def val_epoch(model, dataloader, bbox_criterion, class_criterion, device):
    model.eval()
    total_loss = 0
    with torch.no_grad():
        for batch_x, batch_bbox, batch_classes in dataloader:
            batch_x = batch_x.to(device)
            batch_bbox = batch_bbox.to(device)
            batch_classes = batch_classes.to(device)

            pred_bbox, pred_classes = model(batch_x)
            bbox_loss = bbox_criterion(pred_bbox, batch_bbox)
            class_loss = class_criterion(pred_classes, batch_classes)
            loss = bbox_loss + class_loss

            total_loss += loss.item()

    return total_loss / len(dataloader)

def create_dummy_dataset(num_samples=100, input_size=256):
    """Create dummy dataset for testing."""
    X = torch.randn(num_samples, input_size)
    bbox = torch.randn(num_samples, 4)
    classes = torch.randint(0, 10, (num_samples,))
    return TensorDataset(X, bbox, classes)

def train_model(
    exp_name="exp1",
    architecture_config=None,
    num_epochs=5,
    batch_size=32,
    learning_rate=0.001,
    check_dead_neurons_interval=1,
):
    if torch.cuda.is_available():
        device = torch.device("cuda")
        torch.backends.cudnn.benchmark = True
        print(f"Using device: cuda ({torch.cuda.get_device_name(0)})")
    else:
        device = torch.device("cpu")
        print("WARNING: CUDA unavailable, falling back to CPU (slow)")

    # Initialize logger
    logger = ExperimentLogger(exp_name)

    # Create model
    model = CustomObjectDetectionModel(input_channels=256, architecture_config=architecture_config)
    model.to(device)

    # Log architecture
    logger.log_architecture(
        layers=len(architecture_config["backbone"]) + len(architecture_config["neck"]) + len(architecture_config["head"]),
        neurons_per_layer=architecture_config,
        activation_fn="relu",
        reason="Initial random large architecture",
    )

    # Create dummy dataset
    dataset = create_dummy_dataset(num_samples=200)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    val_dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    # Training setup
    bbox_criterion = nn.MSELoss()
    class_criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    monitor = PerformanceMonitor()

    # Training loop
    for epoch in range(num_epochs):
        train_loss = train_epoch(model, dataloader, optimizer, bbox_criterion, class_criterion, device)
        val_loss = val_epoch(model, val_dataloader, bbox_criterion, class_criterion, device)

        monitor.update(epoch, train_loss, val_loss)
        logger.log_metrics(epoch, train_loss, val_loss)

        print(f"Epoch {epoch+1}/{num_epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

        # Check for dead neurons
        if epoch % check_dead_neurons_interval == 0:
            dead_neurons = NeuronAnalyzer.find_dead_neurons(model, val_dataloader)
            for layer_name, stats in dead_neurons.items():
                print(f"  {layer_name}: {stats['dead_count']}/{stats['total']} dead neurons ({stats['percentage']:.2f}%)")
                logger.log_dead_neurons(layer_name, stats["dead_count"], stats["total"], stats["percentage"])

        # Check for overfitting
        is_overfitting, gap = NeuronAnalyzer.check_overfitting(train_loss, val_loss)
        if is_overfitting:
            logger.log_overfitting(epoch, train_loss, val_loss, gap)
            print(f"  [OVERFITTING] Gap: {gap:.4f}")

        # Check for underfitting
        is_underfitting = NeuronAnalyzer.check_underfitting(train_loss, val_loss)
        if is_underfitting:
            logger.log_underfitting(train_loss, val_loss)
            print(f"  [UNDERFITTING] Detected!")

    # Save logs
    logger.save_metrics()
    logger.save_findings()

    print(f"\n[SUCCESS] Training complete! Logs saved to logs/{exp_name}")
    return model, logger, monitor

if __name__ == "__main__":
    config = {
        "backbone": [512, 1024, 2048],
        "neck": [1024, 512],
        "head": [256, 128],
    }

    model, logger, monitor = train_model(
        exp_name="baseline_large",
        architecture_config=config,
        num_epochs=5,
        batch_size=32,
    )

    print("\nPerformance Summary:")
    print(monitor.get_summary())
