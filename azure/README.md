# Running the experiments as jobs on an Azure GPU VM

This folder provisions a single Ubuntu GPU VM, syncs the repo up, runs each CIFAR-10
experiment as a named **job**, and pulls results back. Each job = one experiment, run via
the existing `run_experiment.py` (training -> logs -> aggregate -> reports -> visuals).

## Prerequisites
- [Azure CLI](https://aka.ms/installazurecli) installed, then `az login`
- An Azure subscription with GPU quota for the chosen VM size (request quota in the portal
  if `vm create` fails with a quota error)
- SSH client (`ssh`/`scp`; `rsync` optional but faster) — bundled with Windows 10/11

## One-time: edit config
Open `config.env` and adjust `RESOURCE_GROUP`, `LOCATION`, `VM_SIZE`, etc.
Defaults: `Standard_NC4as_T4_v3` (NVIDIA T4) in `eastus`, spot pricing on.

## Workflow (run from the repo root, in PowerShell)

```powershell
# 1. Provision the GPU VM (+NVIDIA driver). Prints the public IP.
.\azure\01_provision.ps1

# 2. Upload the code.
.\azure\sync_up.ps1

# 3. Install the Python env on the VM (one time). SSH in:
ssh azureuser@<PUBLIC_IP>
bash ~/dl_sem6_project/azure/02_setup_vm.sh
exit

# 4. Run the jobs (all 12 by default, or pass specific names).
.\azure\run_remote_jobs.ps1
#   or a subset:
.\azure\run_remote_jobs.ps1 exp5_l2_regularization exp3_batch_norm

# 5. Pull results (logs, models, reports, outputs) back to your machine.
.\azure\sync_down.ps1

# 6. IMPORTANT: tear down to stop billing.
.\azure\teardown.ps1
```

## What each file does
| File | Where | Purpose |
|------|-------|---------|
| `config.env` | both | Central config + default `JOBS` list |
| `_lib.ps1` | host | Shared PowerShell helpers |
| `01_provision.ps1` | host | Create RG + GPU VM + NVIDIA driver |
| `sync_up.ps1` | host | Upload code to the VM |
| `02_setup_vm.sh` | VM | Create venv, install CUDA torch + requirements |
| `03_run_jobs.sh` | VM | Job runner: one experiment per job, logs + manifest |
| `run_remote_jobs.ps1` | host | Trigger `03_run_jobs.sh` over SSH |
| `sync_down.ps1` | host | Download results back |
| `teardown.ps1` | host | Delete the resource group (stops billing) |

## Job outputs (on the VM, pulled down by `sync_down.ps1`)
- `azure/job_logs/<exp>.log` — full stdout/stderr for each job
- `azure/job_logs/manifest.tsv` — `job  status  seconds  started` per run
- `logs/<exp>/` — metrics, findings, architecture
- `models/<exp>.pt` — trained checkpoint (used by `inference.py`)
- `reports/*.png`, `reports/RESULTS_SUMMARY.txt` — aggregated visuals/report

## Cost notes
- Spot T4 (`Standard_NC4as_T4_v3`) is roughly **\$0.2–0.5/hr**; all 12 jobs typically
  finish well under an hour. Spot VMs can be evicted — fine for batch experiments; re-run
  if it happens.
- **Always run `teardown.ps1` when done.** A running/stopped-but-allocated GPU VM keeps
  billing.

## Parallelizing later (optional)
Jobs run sequentially on one VM for simplicity. To go faster you can either provision
multiple VMs (one experiment subset each) or launch jobs in the background on a larger VM
(`bash azure/03_run_jobs.sh expX &`). Not wired up by default to keep cost predictable.
