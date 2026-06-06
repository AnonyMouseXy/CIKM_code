#!/bin/bash
#SBATCH --job-name=ftL1r1s            # nom du job
#SBATCH --nodes=2                  # nombre de noeuds
#SBATCH --ntasks-per-node=1         # nombre de taches MPI par noeud
#SBATCH --hint=nomultithread        # réservation des cœurs physiques (pas d'hyperthreading)
#SBATCH --time=10:00:00             # temps d execution maximum demande (HH:MM:SS)
#SBATCH --output=ftL1r1s.out          # nom du fichier de sortie
#SBATCH --error=ftL1r1s.out           # nom du fichier d'erreur (ici en commun avec la sortie)
#SBATCH --gres=gpu:1
#SBATCH --account=nmt@h100
#SBATCH -C h100
#SBATCH --cpus-per-task=16
#SBATCH --mail-type=ALL

MODEL=/lustre/fsmisc/dataset/HuggingFace_Models/meta-llama/Llama-3.2-1B-Instruct
FTDIR=../../results_per_model/Llama-3.1-8B-Instruct/ft_CoT_steps_v1/qlora_4bit_1/exp1

# Get the list of allocated nodes
NODELIST=($(scontrol show hostnames $SLURM_JOB_NODELIST))

# Assign the first 4 nodes for training and the 5th node for vLLM
TRAIN_NODES="${NODELIST[0]}"  # Nodes 0 for training
VLLM_NODE="${NODELIST[1]}"  # Node 1 for vLLM


module purge
module load arch/h100
module load vllm

cd $WORK/CausallyReasoningLLMs/finetuning/reinforcement_learning/
echo "begin"
date
# Run training on the first 4 nodes (Group 1)
srun --nodes=1 --ntasks=1 --nodelist="${NODELIST[0]}" python GRPO_finetuning_with_vllm.py \
    --ft_dir $FTDIR \
    --vllm_server_host $VLLM_NODE &

# Run vLLM server on the 5th node (Group 2)
srun --nodes=1 --ntasks=1 --nodelist="${NODELIST[1]}" trl vllm-serve --model $MODEL &

wait

echo "end"
date