#!/bin/bash
#SBATCH --job-name=ynL8given_info # nom du job
#SBATCH --nodes=1 # nombre de noeuds
#SBATCH --ntasks-per-node=1 # nombre de taches MPI par noeud
#SBATCH --hint=nomultithread # réservation des cœurs physiques (pas d'hyperthreading)
#SBATCH --time=20:00:00 # temps d execution maximum demande (HH:MM:SS)
#SBATCH --output=getbatch.out # nom du fichier de sortie
#SBATCH --error=getbatch.out # nom du fichier d'erreur (ici en commun avec la sortie)
#SBATCH --gres=gpu:1
#SBATCH --account=nmt@h100
#SBATCH -C h100
#SBATCH --cpus-per-task=8
#SBATCH --mail-type=ALL

module purge
module load arch/h100
module load vllm

cd /lustre/fswork/projects/rech/nmt/uqv98zv
cd CausallyReasoningLLMs/finetuning/yes_or_no

python qlora_train_yes_or_no_masked_h100.py ../../results_per_model/Llama-3.1-8B-Instruct/ft_yes_or_no_simple2/masked_given_info/exp1
