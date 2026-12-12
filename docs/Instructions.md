# HPC Run Instructions

These instructions run the completed reservoir-host model experiment on a Cambridge CSD3 Sapphire Rapids node, according to the documentation that you sent me.

The repository should already be located at (based on the script you showed me earlier):

`/home/ajv37/rds/hpc-work/CCIR/Aditya/Viral-Host-Prediction-Project`

The model runner is:

`src/20_run_hpc_reservoir_model.py`

## Environment Compatibility Check

Before starting the HPC run, activate the existing environment:

```bash
source ~/.bashrc
eval "$(mamba shell.bash hook)"
micromamba activate h2o
```

Then run:

```bash
python --version
java -version
R --version
Rscript -e 'cat("R packages:\n"); for (p in c("h2o","plyr","dplyr","reshape2","matrixStats")) { cat(p, "=", as.character(packageVersion(p)), "\n") }'
```

The versions that I currently have are:

```text
h2o = 3.44.0.3
plyr = 1.8.9
dplyr = 1.2.1
reshape2 = 1.4.5
matrixStats = 1.5.0
```

If all commands run successfully, continue with Step 1.

If any command fails or a required package is missing, stop before starting the full experiment and send back the terminal output. The smoke test later in these instructions provides the final compatibility check before the large run. You will likely need the same `h2o` version in order for the R code to run, so let me know if the versions are different.

## Step 1 - Update the repository

On the HPC login node, run:

```bash
cd /home/ajv37/rds/hpc-work/CCIR/Aditya/Viral-Host-Prediction-Project
git pull
```

Then verify that the runner is present:

```bash
ls src/20_run_hpc_reservoir_model.py
```

It should print:

```text
src/20_run_hpc_reservoir_model.py
```

# Step 2 — Create and submit the smoke-test job

First run a very small test to make sure Python, R, Java, H2O, the environment, and the project files all work correctly on the Sapphire node.

Copy the entire command below into the terminal (I just took the script that you showed me and filled in the placeholders):

```bash
cat > reservoir_smoke.sh <<'EOF'
#!/bin/bash

#SBATCH -J reservoir_smoke
#SBATCH -A PARKHILL-SHGB2-SL2-CPU
#SBATCH -p sapphire
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=112
#SBATCH --time=01:00:00
#SBATCH --mail-type=FAIL
#SBATCH --mem=512000

. /etc/profile.d/modules.sh
module purge
module load rhel8/default-sar

source ~/.bashrc
eval "$(mamba shell.bash hook)"
micromamba activate h2o

cd /home/ajv37/rds/hpc-work/CCIR/Aditya/Viral-Host-Prediction-Project

python src/20_run_hpc_reservoir_model.py \
    --smoke-test \
    --threads 112 \
    --h2o-max-mem 400G
EOF
```

This creates:

`reservoir_smoke.sh`

Submit it to SLURM with:

```bash
sbatch reservoir_smoke.sh
```

SLURM will respond with a job ID, for example:

```text
Submitted batch job 12345678
```

That should work properly and test compatability with everything. Send me any bugs or runtime exceptions.

### Check the job

Run:

```bash
squeue -u $USER
```

When the job disappears from the queue, it has finished.

The smoke test should create:

```text
results/hpc_reservoir_model_smoke/reservoir_hpc_results.zip
```

Check that it exists:

```bash
ls -lh results/hpc_reservoir_model_smoke/reservoir_hpc_results.zip
```

If that file exists, continue to Step 3.


# Step 3 — Create the full HPC job

Copy the entire command below into the terminal (once again I just filled in the placeholders from the example script you gave me):

```bash
cat > reservoir_full.sh <<'EOF'
#!/bin/bash

#SBATCH -J viral_reservoir
#SBATCH -A PARKHILL-SHGB2-SL2-CPU
#SBATCH -p sapphire
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=112
#SBATCH --time=36:00:00
#SBATCH --mail-type=FAIL
#SBATCH --mem=512000

. /etc/profile.d/modules.sh
module purge
module load rhel8/default-sar

source ~/.bashrc
eval "$(mamba shell.bash hook)"
micromamba activate h2o

cd /home/ajv37/rds/hpc-work/CCIR/Aditya/Viral-Host-Prediction-Project

python src/20_run_hpc_reservoir_model.py \
    --full \
    --threads 112 \
    --h2o-max-mem 400G
EOF
```

This creates:

`reservoir_full.sh`

The job requests:

- 1 Sapphire Rapids node
- all 112 CPU cores
- 512 GB of node memory
- up to 36 hours
- one multithreaded H2O process

`--ntasks=1` is intentional. This is one H2O program using many CPU threads rather than 112 independent MPI programs.The documentation distinguishes `--ntasks` from `--cpus-per-task` for this kind of thing. 

Submit the full experiment with:

```bash
sbatch reservoir_full.sh
```

Check its status at any time with:

```bash
squeue -u $USER
```


# Step 4 — If the full experiment finishes within 36 hours

Check for:

```bash
ls -lh results/hpc_reservoir_model/reservoir_hpc_results.zip
```

If that file exists and the program reported that the run was completed and validated, the experiment is finished, just check for this file 36 hours later (or earlier depending on when it finishes).

Proceed to Step 6 (provided that the file exists).


# Step 5 — If the 36-hour limit is reached before completion

If SLURM stops the job because it reaches 36 hours, don't delete anything in the results directory.

Create the resume job by copying this entire command into the terminal (just added a `--resume` at the end):

```bash
cat > reservoir_resume.sh <<'EOF'
#!/bin/bash

#SBATCH -J viral_reservoir_resume
#SBATCH -A PARKHILL-SHGB2-SL2-CPU
#SBATCH -p sapphire
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=112
#SBATCH --time=36:00:00
#SBATCH --mail-type=FAIL
#SBATCH --mem=512000

. /etc/profile.d/modules.sh
module purge
module load rhel8/default-sar

source ~/.bashrc
eval "$(mamba shell.bash hook)"
micromamba activate h2o

cd /home/ajv37/rds/hpc-work/CCIR/Aditya/Viral-Host-Prediction-Project

python src/20_run_hpc_reservoir_model.py \
    --full \
    --threads 112 \
    --h2o-max-mem 400G \
    --resume
EOF
```

Submit it with:

```bash
sbatch reservoir_resume.sh
```

If another 36-hour period is reached before completion, just run the same command again (and probably ask the guy who runs this to check on the HPC is since it's highly unlikely it takes that long):

```bash
sbatch reservoir_resume.sh
```

No changes to `reservoir_resume.sh` are required between submissions.

# Step 6 — Send back the final results

When the experiment is fully complete, send back:

```text
results/hpc_reservoir_model/reservoir_hpc_results.zip
```

Check it with the following command if you can't find it for some reason:

```bash
ls -lh results/hpc_reservoir_model/reservoir_hpc_results.zip
```

Let me know if you have any questions.
