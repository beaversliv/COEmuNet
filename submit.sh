#!/bin/bash
#SBATCH --job-name=mulfreq     # create a short name for your job
#SBATCH -A dirac-dp060-gpu
#SBATCH --nodes=1                # node count
#SBATCH --ntasks=4               # total number of tasks per node
#SBATCH --cpus-per-task=4
                                 # total memory per node (4 GB per cpu-core is default)
#SBATCH --gres=gpu:4           # number of gpus per node
#SBATCH --time=10:00:00         # total run time limit (HH:MM:SS)
#! Do not change:
#SBATCH -p ampere
#!Specifies the email address where notifications should be sent.
#SBATCH --mail-user=shiqi.su@stfc.ac.uk
#Specifies that an email should be sent when the job begins, ends, or fails.
#!SBATCH --mail-type=BEGIN,END,FAIL

source activate $HOME/.conda/envs/pinn
export LD_LIBRARY_PATH=$HOME/.conda/envs/pinn/lib:$LD_LIBRARY_PATH
# Set master address and port for PyTorch distributed
export MASTER_ADDR=$(hostname)
export MASTER_PORT=$(python -c "import socket; s=socket.socket(socket.AF_INET, socket.SOCK_STREAM); s.bind(('', 0)); print(s.getsockname()[1]); s.close()")
# Check if MASTER_ADDR and MASTER_PORT are set correctly

echo "MASTER_ADDR: $MASTER_ADDR"
echo "MASETER_PORT:$MASTER_PORT"

GPU_ID=$(( SLURM_PROCID % 4 ))
# Set CUDA_VISIBLE_DEVICES for this task
export CUDA_VISIBLE_DEVICES=$GPU_ID

. /etc/profile.d/modules.sh
module purge                               # Removes all modules still loaded
module load rhel8/default-amp              # REQUIRED - loads the basic environment
module load cuda/11.8
module load cudnn/8.9_cuda-11.8

output_name="coemunet"
workdir="/home/dc-su2/COEmuNet"
config="config/mulfreq_dataset.yaml"
application="main.py\
            --config $config \
            --epochs 50 --lr 0.0001 --alpha 0.8 --batch_size 256\
            --seed 1234\
            --use_scheduler True --scheduler_type CosineAnnealingLR --T_max 50\
            --stage 2 --resume_checkpoint /home/dc-su2/rds/rds-dirac-dp225-5J9PXvIKVV8/3DResNet/grid64/mulfreq/pretrained_tanh_1/best_sofar_pretrained_tanh_1.pth\
            --save_path /home/dc-su2/rds/rds-dirac-dp225-5J9PXvIKVV8/picnn/mulfreq/${output_name} \
            --log_file ${output_name}.txt --model_file ${output_name}.pth --pkl_file ${output_name}.pkl \
            --history_img ${output_name}.png --img_dir /home/dc-su2/rds/rds-dirac-dp225-5J9PXvIKVV8/picnn/mulfreq/${output_name}/img"
# --use_scheduler True --scheduler_type StepLR --step_size 40 --gamma 0.1\
# application="test.py"
CMD="srun $HOME/.conda/envs/pinn/bin/python $application"
###############################################################
### You should not have to change anything below this line ####
###############################################################

cd $workdir
echo -e "Changed directory to `pwd`.\n"

JOBID=$SLURM_JOB_ID

echo -e "JobID: $JOBID\n======"
echo "Time: `date`"
echo "Running on master node: `hostname`"
echo "Current directory: `pwd`"

echo -e "\nnumtasks=$SLURM_NTASKS, numnodes=$SLURM_JOB_NUM_NODES"
# Print available GPUs and node information
echo -e "Task ID: $SLURM_PROCID, Node: $(hostname), Using GPU: $CUDA_VISIBLE_DEVICES"
echo -e "Experiment: $output_name"
echo -e "\nExecuting command:\n==================\n$CMD\n"
eval $CMD
# while kill -0 $TRAIN_PID 2> /dev/null; do
#     echo "GPU Utilization at $(date):"
#     nvidia-smi --query-gpu=utilization.gpu,utilization.memory,memory.total,memory.used --format=csv
#     sleep 300  # Wait for 5 minutes
# done

# # Wait for the training process to finish
# wait $TRAIN_PID
echo "Job completed."