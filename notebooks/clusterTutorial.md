# 1. Connecting to the cluster

## On campus or VPN

```bash
ssh nnaranjo-25>@gpu-gw.enst.fr
```

## Shortcut (optional, if configured)

```bash
ssh cluster
```

## From outside without VPN

```bash
ssh <tp-username>@ssh.enst.fr
ssh <tp-username>@gpu-gw
```

***

# 2. Login node vs compute nodes

After login:

```bash
hostname
```

* `gpu-gw` → login node (do NOT run heavy jobs here)
* `nodeXX` → compute node (jobs run here via Slurm)

***

# 3. Running jobs

## Interactive job (for debugging)

```bash
sinteractive
```

Wait until allocated, then:

```bash
hostname
```

Exit:

```bash
exit
```

***

## Batch job (main workflow)

Submit a job:

```bash
sbatch sbatch/run_all.sbatch
```

Output:

```
Submitted batch job <JOBID>
```

***

# 4. Monitoring jobs

## List your jobs

```bash
squeue -u $USER
```

Example:

```
JOBID PARTITION NAME ST TIME NODES NODELIST(REASON)
12345 cpu-high job  R  0:10 1 node19
```

***

## Job states

| State | Meaning    |
| ----- | ---------- |
| R     | Running    |
| PD    | Pending    |
| CG    | Completing |
| F     | Failed     |

***

## Why a job is pending

```bash
scontrol show job <JOBID>
```

Look for:

```
Reason=Resources
```

***

# 5. Real-time monitoring

## Follow logs (most important for debugging)

```bash
tail -f logs/run_all.out
```

Or per step:

```bash
tail -f logs/item_churn.out
tail -f logs/user_churn.out
```

***

# 6. Canceling jobs

```bash
scancel <JOBID>
```

***

# 7. Job history

```bash
sacct -u $USER
```

***

# 8. Cluster resources

## Available partitions

```bash
sinfo
```

Example:

```
PARTITION AVAIL NODES STATE
cpu-high  up    10    idle
P100      up     6    mix
A100      up     4    alloc
```

***

## Nodes list

```bash
sinfo -N
```

***

## Detailed node info

```bash
scontrol show node node19
```

***

# 9. Checking cluster load

## All jobs in cluster

```bash
squeue
```

***

## Your jobs refreshing every 5 seconds

```bash
watch -n 5 squeue -u $USER
```

***

# 10. Inside jobs (debugging useful info)

Add to your sbatch script:

```bash
echo "Node: $(hostname)"
echo "CPUs: $(nproc)"
echo "Start time: $(date)"
```

***

# 11. File transfers (official way)

Use **ids-store**, not gpu-gw.

## Upload file

```bash
scp file.py <tp-username>@ids-store.enst.fr:~/
```

## Download file

```bash
scp <tp-username>@ids-store.enst.fr:~/file.json .
```

## Recommended (large sync)

```bash
rsync -avz folder/ <tp-username>@ids-store.enst.fr:~/folder/
```

***

# 12. Storage usage

```bash
du -sh *
df -h
```

***

# 13. Modules (software environment)

## Search software

```bash
module spider cuda
```

## Load module

```bash
module load cuda/12.9
```

## List loaded modules

```bash
module list
```

## Reset environment

```bash
module purge
```

***

# 14. Minimal correct Slurm script structure

```bash
#!/bin/bash
#SBATCH --job-name=test
#SBATCH --output=logs/test.out
#SBATCH --error=logs/test.err
#SBATCH --partition=cpu-high
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00

source ~/miniconda3/etc/profile.d/conda.sh
conda activate base

cd ~/churn_project/amazon_flat_models

python src/script.py
```

***

# 15. Typical workflow

```bash
# 1. Connect
ssh <user>@gpu-gw.enst.fr

# 2. Go to project
cd churn_project/amazon_flat_models

# 3. Submit job
sbatch sbatch/run_all.sbatch

# 4. Monitor
squeue -u $USER

# 5. Check logs
tail -f logs/run_all.out
```

***

# 16. Common mistakes

## Running code on login node

Wrong:

```bash
python script.py
```

Correct:

```bash
sbatch script.sbatch
```

***

## Wrong file paths

Use project-relative paths:

```bash
../results/...
```

Not:

```bash
~/churn_project/results/...
```

***

## Job not starting

Check:

```bash
squeue -u $USER
scontrol show job <JOBID>
```

***

# 17. Key commands summary

```bash
ssh <user>@gpu-gw.enst.fr
sinteractive
sbatch file.sbatch
squeue -u $USER
tail -f logs/file.out
scancel JOBID
sinfo
sacct -u $USER
```
