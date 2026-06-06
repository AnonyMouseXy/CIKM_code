#!/bin/bash
#SBATCH --job-name=ftL8s3500             # nom du job
#SBATCH --nodes=1                   # nombre de noeuds
#SBATCH --ntasks-per-node=1         # nombre de taches MPI par noeud
#SBATCH --hint=nomultithread        # réservation des cœurs physiques (pas d'hyperthreading)
#SBATCH --time=20:00:00             # temps d execution maximum demande (HH:MM:SS)
#SBATCH --output=ftL8r12s.out          # nom du fichier de sortie
#SBATCH --error=ftL8r12s.out           # nom du fichier d'erreur (ici en commun avec la sortie)
#SBATCH --gres=gpu:1
#SBATCH --account=nmt@h100
#SBATCH -C h100
#SBATCH --cpus-per-task=8
#SBATCH --mail-type=ALL


module purge
module load arch/h100
module load pytorch-gpu
source $WORK/llm_env_cu124/bin/activate
cd $WORK


cd CausallyReasoningLLMs/finetuning
python qlora_finetuning_h100.py ../results_per_model/Llama-3.1-8B-Instruct/ft_CoT_steps_v2/qlora_12_limited_samples/3500_samples
