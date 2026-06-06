#!/bin/bash
#SBATCH --job-name=ftL8r12s              # nom du job
#SBATCH --nodes=1                   # nombre de noeuds
#SBATCH --ntasks-per-node=1         # nombre de taches MPI par noeud
#SBATCH --hint=nomultithread        # réservation des cœurs physiques (pas d'hyperthreading)
#SBATCH --time=20:00:00             # temps d execution maximum demande (HH:MM:SS)
#SBATCH --output=testftL8r1s.out          # nom du fichier de sortie
#SBATCH --error=testftL8r1s.out           # nom du fichier d'erreur (ici en commun avec la sortie)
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

cd CausallyReasoningLLMs/finetuning/task_by_task
python multitask_finetuning.py ../../results_per_model/Llama-3.1-8B-Instruct/ft_single_task_mono_formulation/qlora_4bit_1/exp1_randomly_shuffled_tasks
