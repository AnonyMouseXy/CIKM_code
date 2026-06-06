#!/bin/bash
#SBATCH --job-name=rlynL1              # nom du job
#SBATCH --nodes=1                   # nombre de noeuds
#SBATCH --ntasks-per-node=2         # nombre de taches MPI par noeud
#SBATCH --hint=nomultithread        # réservation des cœurs physiques (pas d'hyperthreading)
#SBATCH --time=20:00:00             # temps d execution maximum demande (HH:MM:SS)
#SBATCH --output=getbatch.out          # nom du fichier de sortie
#SBATCH --error=getbatch.out           # nom du fichier d'erreur (ici en commun avec la sortie)
#SBATCH --gres=gpu:2
#SBATCH --account=nmt@h100
#SBATCH -C h100
#SBATCH --cpus-per-task=8
#SBATCH --mail-type=ALL

module purge
module load arch/h100
module load vllm

cd $WORK

cd CausallyReasoningLLMs/finetuning/reinforcement_learning

MODEL=/lustre/fsmisc/dataset/HuggingFace_Models/meta-llama/Llama-3.2-1B-Instruct
FTDIR=../../results_per_model/Llama-3.2-1B-Instruct/rl/yesno_in_generation/test1
export PATH=~/.local/bin:$PATH
CUDA_VISIBLE_DEVICES='0' trl vllm-serve --model $MODEL &
CUDA_VISIBLE_DEVICES='1' python test_GRPO_finetuning_on_a_few_batches.py --ft_dir $FTDIR --vllm_server_host ip-0-0-0-0  --batches 1
