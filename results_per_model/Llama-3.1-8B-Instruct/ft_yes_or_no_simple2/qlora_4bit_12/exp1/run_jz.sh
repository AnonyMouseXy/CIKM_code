#!/bin/bash
#SBATCH --job-name=ftr12              # nom du job
#SBATCH --nodes=1                   # nombre de noeuds
#SBATCH --ntasks-per-node=1         # nombre de taches MPI par noeud
#SBATCH --hint=nomultithread        # réservation des cœurs physiques (pas d'hyperthreading)
#SBATCH --time=9:00:00             # temps d execution maximum demande (HH:MM:SS)
#SBATCH --output=getbatch.out          # nom du fichier de sortie
#SBATCH --error=getbatch.out           # nom du fichier d'erreur (ici en commun avec la sortie)
#SBATCH --gres=gpu:1
#SBATCH --account=nmt@a100
#SBATCH -C a100
#SBATCH --cpus-per-task=8
#SBATCH --mail-type=ALL

module purge
module load cudnn/8.9.7.29-cuda # pour tf
module load python 
cd $WORK
source llm_env_cu124/bin/activate

cd CausallyReasoningLLMs/finetuning
python qlora_finetuning.py ../results_per_model/Llama-3.1-8B-Instruct/ft_yes_or_no_simple2/qlora_4bit_12/exp1
