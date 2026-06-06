#!/bin/bash
#SBATCH --job-name=clearbaselines              # nom du job
#SBATCH --nodes=1                   # nombre de noeuds
#SBATCH --ntasks-per-node=1         # nombre de taches MPI par noeud
#SBATCH --hint=nomultithread        # réservation des cœurs physiques (pas d'hyperthreading)
#SBATCH --time=20:00:00             # temps d execution maximum demande (HH:MM:SS)
#SBATCH --output=getbatch.out          # nom du fichier de sortie
#SBATCH --error=getbatch.out           # nom du fichier d'erreur (ici en commun avec la sortie)
#SBATCH --gres=gpu:1
#SBATCH --account=nmt@h100
#SBATCH -C h100
#SBATCH --cpus-per-task=8
#SBATCH --mail-type=ALL

module purge
module load arch/h100
module load vllm
cd $WORK
cd CausallyReasoningLLMs/evaluation/generalization_on_clear

python generation_vllm_baselines_yes_or_no_clear.py