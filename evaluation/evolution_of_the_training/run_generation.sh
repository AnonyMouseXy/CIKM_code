#!/bin/bash
#SBATCH --job-name=generate              # nom du job
#SBATCH --nodes=1                   # nombre de noeuds
#SBATCH --ntasks-per-node=1         # nombre de taches MPI par noeud
#SBATCH --hint=nomultithread        # réservation des cœurs physiques (pas d'hyperthreading)
#SBATCH --time=20:00:00             # temps d execution maximum demande (HH:MM:SS)
#SBATCH --output=generate.out          # nom du fichier de sortie
#SBATCH --error=generate.out           # nom du fichier d'erreur (ici en commun avec la sortie)
#SBATCH --gres=gpu:1
#SBATCH --account=nmt@h100
#SBATCH -C h100
#SBATCH --cpus-per-task=8
#SBATCH --mail-type=ALL


module purge
module load arch/h100
module load vllm

cd $WORK/CausallyReasoningLLMs/evaluation/evolution_of_the_training

python generation_vllm_lora_not_quantized_on_all_checkpoints.py