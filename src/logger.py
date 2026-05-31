import json
import os
from datetime import datetime
from pathlib import Path

class ExperimentLogger:
    def __init__(self, exp_name):
        self.exp_name = exp_name
        self.logs_dir = Path("logs") / exp_name
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.metrics = {}
        self.architecture_info = {}
        self.findings = []
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    def log_architecture(self, layers, neurons_per_layer, activation_fn, reason):
        self.architecture_info = {
            "layers": layers,
            "neurons_per_layer": neurons_per_layer,
            "activation_function": activation_fn,
            "reason_for_change": reason,
        }
        self._save_json("architecture.json", self.architecture_info)

    def log_metrics(self, epoch, train_loss, val_loss, train_acc=None, val_acc=None):
        if "metrics" not in self.metrics:
            self.metrics["metrics"] = []
        self.metrics["metrics"].append({
            "epoch": epoch,
            "train_loss": float(train_loss),
            "val_loss": float(val_loss),
            "train_acc": float(train_acc) if train_acc else None,
            "val_acc": float(val_acc) if val_acc else None,
        })

    def log_dead_neurons(self, layer_name, dead_count, total_neurons, percentage):
        finding = {
            "type": "dead_neurons",
            "layer": layer_name,
            "dead_count": dead_count,
            "total_neurons": total_neurons,
            "percentage": float(percentage),
        }
        self.findings.append(finding)
        self._append_finding(finding)

    def log_overfitting(self, epoch, train_loss, val_loss, gap):
        finding = {
            "type": "overfitting_detected",
            "epoch": epoch,
            "train_loss": float(train_loss),
            "val_loss": float(val_loss),
            "gap": float(gap),
        }
        self.findings.append(finding)
        self._append_finding(finding)

    def log_underfitting(self, train_loss, val_loss):
        finding = {
            "type": "underfitting_detected",
            "train_loss": float(train_loss),
            "val_loss": float(val_loss),
        }
        self.findings.append(finding)
        self._append_finding(finding)

    def log_tweak(self, tweak_type, change_description, reason):
        finding = {
            "type": "architecture_tweak",
            "tweak_type": tweak_type,
            "change": change_description,
            "reason": reason,
        }
        self.findings.append(finding)
        self._append_finding(finding)

    def save_metrics(self):
        self._save_json("metrics.json", self.metrics)

    def save_findings(self):
        findings_dict = {
            "total_findings": len(self.findings),
            "findings": self.findings,
        }
        self._save_json("findings.json", findings_dict)

    def _save_json(self, filename, data):
        filepath = self.logs_dir / filename
        with open(filepath, "w") as f:
            json.dump(data, f, indent=2)

    def _append_finding(self, finding):
        findings_file = self.logs_dir / "findings_log.txt"
        with open(findings_file, "a") as f:
            f.write(json.dumps(finding) + "\n")
