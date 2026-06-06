#!/bin/bash
#SBATCH --job-name=rlL8r12            # nom du job
#SBATCH --nodes=1                  # nombre de noeuds
#SBATCH --ntasks-per-node=1         # nombre de taches MPI par noeud
#SBATCH --hint=nomultithread        # réservation des cœurs physiques (pas d'hyperthreading)
#SBATCH --time=20:00:00             # temps d execution maximum demande (HH:MM:SS)
#SBATCH --output=ftL8r1s.out          # nom du fichier de sortie
#SBATCH --error=ftL8r1s.out           # nom du fichier d'erreur (ici en commun avec la sortie)
#SBATCH --gpus=2
#SBATCH --gres=gpu:2
#SBATCH --account=nmt@h100
#SBATCH -C h100
#SBATCH --cpus-per-task=16
#SBATCH --mail-type=ALL

MODEL=/lustre/fsmisc/dataset/HuggingFace_Models/meta-llama/Llama-3.1-8B-Instruct
FTDIR=../../results_per_model/Llama-3.1-8B-Instruct/rl/yesno_in_generation/test2_cheap

module purge
module load arch/h100
module load vllm
cd $WORK/CausallyReasoningLLMs/finetuning/reinforcement_learning/

export PATH=~/.local/bin:$PATH

echo "begin"
date

CUDA_VISIBLE_DEVICES='0' trl vllm-serve --model $MODEL > /dev/null 2>&1 & # pour pas lire
CUDA_VISIBLE_DEVICES='1' python test_GRPO_finetuning_on_a_few_batches.py --ft_dir $FTDIR --vllm_server_host ip-0-0-0-0 --batches 5

echo "end"
date
