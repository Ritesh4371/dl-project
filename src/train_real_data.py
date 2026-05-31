import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingLR
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from logger import ExperimentLogger
from analysis import NeuronAnalyzer, PerformanceMonitor
from data_loader import load_cifar10, load_mnist, load_fashion_mnist
from optimized_model import ImageClassifier, LightweightClassifier

def train_epoch(model, dataloader, optimizer, criterion, device, scaler=None):
    """Train for one epoch with optional mixed precision."""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for batch_x, batch_y in dataloader:
        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)

        optimizer.zero_grad()

        # Mixed precision training (optional)
        if scaler:
            with torch.cuda.amp.autocast():
                outputs = model(batch_x)
                loss = criterion(outputs, batch_y)
                if hasattr(model, 'get_l2_regularization'):
                    loss += model.get_l2_regularization()

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            if hasattr(model, 'get_l2_regularization'):
                loss += model.get_l2_regularization()

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        total_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += batch_y.size(0)
        correct += (predicted == batch_y).sum().item()

    avg_loss = total_loss / len(dataloader)
    accuracy = 100 * correct / total
    return avg_loss, accuracy

def val_epoch(model, dataloader, criterion, device):
    """Validate for one epoch."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for batch_x, batch_y in dataloader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)

            total_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += batch_y.size(0)
            correct += (predicted == batch_y).sum().item()

    avg_loss = total_loss / len(dataloader)
    accuracy = 100 * correct / total
    return avg_loss, accuracy

def train_model(
    exp_name="exp",
    dataset_name="cifar10",
    model_config=None,
    num_epochs=20,
    batch_size=32,
    learning_rate=0.001,
    optimizer_type="adam",
    scheduler_type=None,
    use_mixed_precision=False,
    model_type="standard",
):
    """
    Train a model on real data with various optimizations.

    Parameters:
    - model_type: "standard" or "lightweight"
    - optimizer_type: "adam", "sgd", "adamw"
    - scheduler_type: "plateau", "cosine", None
    - use_mixed_precision: bool
    """

    if torch.cuda.is_available():
        device = torch.device("cuda")
        torch.backends.cudnn.benchmark = True
        print(f"Using device: cuda ({torch.cuda.get_device_name(0)})")
    else:
        device = torch.device("cpu")
        print("WARNING: CUDA unavailable, falling back to CPU (slow)")
    print(f"Dataset: {dataset_name}, Model: {model_type}")

    # Initialize logger
    logger = ExperimentLogger(exp_name)

    # Load data
    if dataset_name == "cifar10":
        train_loader, val_loader, test_loader = load_cifar10(batch_size=batch_size)
        num_classes = 10
        input_channels = 3
    elif dataset_name == "mnist":
        train_loader, val_loader, test_loader = load_mnist(batch_size=batch_size)
        num_classes = 10
        input_channels = 1
    elif dataset_name == "fashion_mnist":
        train_loader, val_loader, test_loader = load_fashion_mnist(batch_size=batch_size)
        num_classes = 10
        input_channels = 1
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")

    # Create model
    if model_type == "standard":
        model = ImageClassifier(
            input_channels=input_channels,
            num_classes=num_classes,
            architecture=model_config,
            dropout_rate=model_config.get('dropout_rate', 0.0) if model_config else 0.0,
            use_batch_norm=model_config.get('use_batch_norm', True) if model_config else True,
            use_separable=model_config.get('use_separable', False) if model_config else False,
            l2_reg=model_config.get('l2_reg', 0.0) if model_config else 0.0,
        )
    elif model_type == "lightweight":
        width_mult = model_config.get('width_mult', 1.0) if model_config else 1.0
        dropout_rate = model_config.get('dropout_rate', 0.0) if model_config else 0.0
        model = LightweightClassifier(
            input_channels=input_channels,
            num_classes=num_classes,
            width_mult=width_mult,
            dropout_rate=dropout_rate,
        )

    model.to(device)
    total_params, trainable_params = model.count_parameters()
    print(f"Model parameters - Total: {total_params}, Trainable: {trainable_params}")

    # Log architecture
    logger.log_architecture(
        layers=sum(1 for _ in model.modules() if isinstance(_, nn.Linear)),
        neurons_per_layer=str(model_config) if model_config else "auto",
        activation_fn="ReLU",
        reason=f"Real data training - {model_type} model with batch_size={batch_size}",
    )

    # Loss function
    criterion = nn.CrossEntropyLoss()

    # Optimizer
    if optimizer_type == "adam":
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    elif optimizer_type == "adamw":
        optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    elif optimizer_type == "sgd":
        optimizer = optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9, weight_decay=5e-4)
    else:
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # Learning rate scheduler
    scheduler = None
    if scheduler_type == "plateau":
        scheduler = ReduceLROnPlateau(optimizer, 'min', factor=0.5, patience=3)
    elif scheduler_type == "cosine":
        scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs)

    # Mixed precision scaler
    scaler = torch.cuda.amp.GradScaler() if use_mixed_precision and device.type == 'cuda' else None

    monitor = PerformanceMonitor()
    start_time = time.time()

    # Training loop
    for epoch in range(num_epochs):
        epoch_start = time.time()

        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, device, scaler)
        val_loss, val_acc = val_epoch(model, val_loader, criterion, device)

        epoch_time = time.time() - epoch_start

        monitor.update(epoch, train_loss, val_loss, train_acc, val_acc)
        logger.log_metrics(epoch, train_loss, val_loss, train_acc, val_acc)

        print(f"Epoch {epoch+1}/{num_epochs} | Time: {epoch_time:.2f}s | "
              f"Train Loss: {train_loss:.4f} Acc: {train_acc:.2f}% | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.2f}%")

        # Check for dead neurons every few epochs
        if epoch % max(1, num_epochs // 5) == 0:
            dead_neurons = NeuronAnalyzer.find_dead_neurons(model, val_loader)
            dead_summary = {k: v['percentage'] for k, v in dead_neurons.items() if 'percentage' in v}
            if dead_summary:
                avg_dead = sum(dead_summary.values()) / len(dead_summary)
                print(f"  Dead neurons (avg): {avg_dead:.1f}%")
                for layer, pct in list(dead_summary.items())[:3]:
                    logger.log_dead_neurons(layer, int(pct), 100, pct)

        # Check overfitting/underfitting
        is_overfitting, gap = NeuronAnalyzer.check_overfitting(train_loss, val_loss, threshold=0.2)
        if is_overfitting:
            logger.log_overfitting(epoch, train_loss, val_loss, gap)
            print(f"  [OVERFITTING] Gap: {gap:.4f}")

        # Update scheduler
        if scheduler:
            if isinstance(scheduler, ReduceLROnPlateau):
                scheduler.step(val_loss)
            else:
                scheduler.step()

    # Save logs
    logger.save_metrics()
    logger.save_findings()

    # Save model checkpoint for inference
    models_dir = Path(__file__).parent.parent / 'models'
    models_dir.mkdir(exist_ok=True)
    ckpt_path = models_dir / f'{exp_name}.pt'
    torch.save({
        'state_dict': model.state_dict(),
        'model_type': model_type,
        'model_config': model_config,
        'num_classes': num_classes,
        'input_channels': input_channels,
        'dataset': dataset_name,
        'exp_name': exp_name,
        'val_acc': monitor.get_summary().get('best_val_acc'),
    }, ckpt_path)
    print(f"[CHECKPOINT] Saved model to {ckpt_path}")

    total_time = time.time() - start_time
    print(f"\n[SUCCESS] Training complete in {total_time/60:.1f} minutes! Logs saved to logs/{exp_name}")

    return model, logger, monitor

if __name__ == "__main__":
    config = {
        'conv_channels': [32, 64, 128],
        'dense_layers': [256, 128],
        'dropout_rate': 0.3,
        'use_batch_norm': True,
        'use_separable': False,
        'l2_reg': 0.0001,
    }

    model, logger, monitor = train_model(
        exp_name="test_cifar10",
        dataset_name="cifar10",
        model_config=config,
        num_epochs=5,
        batch_size=64,
        learning_rate=0.001,
        optimizer_type="adam",
        scheduler_type="cosine",
        use_mixed_precision=False,
    )

    print("\nPerformance Summary:")
    print(monitor.get_summary())
