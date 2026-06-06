#!/bin/bash
#SBATCH --job-name=rlL1r12            # nom du job
#SBATCH --nodes=1                  # nombre de noeuds
#SBATCH --ntasks-per-node=1         # nombre de taches MPI par noeud
#SBATCH --hint=nomultithread        # réservation des cœurs physiques (pas d'hyperthreading)
#SBATCH --time=20:00:00             # temps d execution maximum demande (HH:MM:SS)
#SBATCH --output=ftL1r1s.out          # nom du fichier de sortie
#SBATCH --error=ftL1r1s.out           # nom du fichier d'erreur (ici en commun avec la sortie)
#SBATCH --gpus=2
#SBATCH --gres=gpu:2
#SBATCH --account=nmt@h100
#SBATCH -C h100
#SBATCH --cpus-per-task=16
#SBATCH --mail-type=ALL

MODEL=/lustre/fsmisc/dataset/HuggingFace_Models/meta-llama/Llama-3.2-1B-Instruct
FTDIR=../../results_per_model/Llama-3.2-1B-Instruct/rl/yesno_in_generation/exp2

module purge
module load arch/h100
module load vllm
cd $WORK/CausallyReasoningLLMs/finetuning/reinforcement_learning/

export PATH=~/.local/bin:$PATH

echo "begin"
date

CUDA_VISIBLE_DEVICES='0' trl vllm-serve --model $MODEL &
CUDA_VISIBLE_DEVICES='1' python GRPO_finetuning_with_vllm.py --ft_dir $FTDIR --vllm_server_host ip-0-0-0-0 

echo "end"
date
