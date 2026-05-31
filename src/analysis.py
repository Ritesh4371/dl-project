import torch
import torch.nn as nn
import numpy as np

class NeuronAnalyzer:
    @staticmethod
    def find_dead_neurons(model, dataloader, threshold=0.0):
        """Identify neurons with near-zero activation across dataset."""
        dead_neurons = {}
        activations_dict = {}
        device = next(model.parameters()).device

        def hook_fn(name):
            def hook(module, input, output):
                if name not in activations_dict:
                    activations_dict[name] = []
                activations_dict[name].append(output.detach().cpu().numpy())
            return hook

        # Register hooks on all linear layers
        hooks = []
        for name, module in model.named_modules():
            if isinstance(module, nn.Linear):
                hook = module.register_forward_hook(hook_fn(name))
                hooks.append(hook)

        # Run forward pass on all data
        model.eval()
        with torch.no_grad():
            for batch_data in dataloader:
                batch = batch_data[0].to(device)
                model(batch)

        # Remove hooks
        for hook in hooks:
            hook.remove()

        # Calculate dead neurons per layer
        for name, acts in activations_dict.items():
            acts = np.concatenate(acts, axis=0)
            mean_activation = np.mean(np.abs(acts), axis=0)
            dead = np.sum(mean_activation <= threshold)

            dead_neurons[name] = {
                "dead_count": int(dead),
                "total": len(mean_activation),
                "percentage": (dead / len(mean_activation)) * 100 if len(mean_activation) > 0 else 0,
                "mean_activation": float(np.mean(mean_activation)),
            }

        return dead_neurons

    @staticmethod
    def check_overfitting(train_loss, val_loss, threshold=0.1):
        """Check if validation loss is significantly worse than training loss."""
        gap = val_loss - train_loss
        return gap > threshold, gap

    @staticmethod
    def check_underfitting(train_loss, val_loss, threshold=0.05):
        """Check if both losses are high and close together."""
        both_high = train_loss > 0.5 and val_loss > 0.5
        gap_small = abs(val_loss - train_loss) < threshold
        return both_high and gap_small

    @staticmethod
    def get_model_capacity(model):
        """Calculate total parameters and estimate model capacity."""
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        return {
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "frozen_parameters": total_params - trainable_params,
        }

class PerformanceMonitor:
    def __init__(self):
        self.history = {
            "train_loss": [],
            "val_loss": [],
            "train_acc": [],
            "val_acc": [],
            "epochs": [],
        }

    def update(self, epoch, train_loss, val_loss, train_acc=None, val_acc=None):
        self.history["epochs"].append(epoch)
        self.history["train_loss"].append(train_loss)
        self.history["val_loss"].append(val_loss)
        if train_acc is not None:
            self.history["train_acc"].append(train_acc)
        if val_acc is not None:
            self.history["val_acc"].append(val_acc)

    def get_summary(self):
        return {
            "best_train_loss": min(self.history["train_loss"]) if self.history["train_loss"] else None,
            "best_val_loss": min(self.history["val_loss"]) if self.history["val_loss"] else None,
            "final_train_loss": self.history["train_loss"][-1] if self.history["train_loss"] else None,
            "final_val_loss": self.history["val_loss"][-1] if self.history["val_loss"] else None,
            "total_epochs": len(self.history["epochs"]),
        }
