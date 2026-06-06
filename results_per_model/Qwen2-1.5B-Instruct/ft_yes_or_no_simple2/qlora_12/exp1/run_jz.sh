#!/bin/bash
#SBATCH --job-name=ftQ1.5              # nom du job
#SBATCH --nodes=1                   # nombre de noeuds
#SBATCH --ntasks-per-node=1         # nombre de taches MPI par noeud
#SBATCH --hint=nomultithread        # réservation des cœurs physiques (pas d'hyperthreading)
#SBATCH --time=13:00:00             # temps d execution maximum demande (HH:MM:SS)
#SBATCH --output=ftQ1.5r12s.out          # nom du fichier de sortie
#SBATCH --error=ftQ1.5r12s.out           # nom du fichier d'erreur (ici en commun avec la sortie)
#SBATCH --gres=gpu:1
#SBATCH --account=nmt@h100
#SBATCH -C h100
#SBATCH --cpus-per-task=8
#SBATCH --mail-type=ALL


module purge
module load arch/h100
module load pytorch-gpu
source $WORK/ft_env_h100_052026/bin/activate
export PYTHONNOUSERSITE=1
cd $WORK


cd CausallyReasoningLLMs/finetuning
python qlora_finetuning_h100.py ../results_per_model/Qwen2-1.5B-Instruct/ft_yes_or_no_simple2/qlora_12/exp1
