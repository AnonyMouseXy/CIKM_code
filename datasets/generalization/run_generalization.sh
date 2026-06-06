#!/bin/bash
#SBATCH --job-name=ynL8exp4              # nom du job
#SBATCH --nodes=1                   # nombre de noeuds
#SBATCH --ntasks-per-node=1         # nombre de taches MPI par noeud
#SBATCH --hint=nomultithread        # réservation des cœurs physiques (pas d'hyperthreading)
#SBATCH --time=13:00:00             # temps d execution maximum demande (HH:MM:SS)
#SBATCH --output=ftL8r12s.out          # nom du fichier de sortie
#SBATCH --error=ftL8r12s.out           # nom du fichier d'erreur (ici en commun avec la sortie)
#SBATCH --gres=gpu:1
#SBATCH --account=nmt@h100
#SBATCH -C h100
#SBATCH --cpus-per-task=8
#SBATCH --mail-type=ALL


module purge
module load arch/h100
module load vllm

cd $WORK
cd CausallyReasoningLLMs/evaluation

for f in results_per_model/Llama-3.1-8B-Instruct/ft_CoT_steps_v2/qlora_12/exp1/2025-04-10_19-24-47 results_per_model/Llama-3.2-1B-Instruct/ft_CoT_steps_v2/qlora_12/exp1/2025-04-28_14-41-25 results_per_model/Llama-3.2-3B-Instruct/ft_CoT_steps_v2/qlora_12/exp1/2025-04-28_14-51-22 
do
    echo $f
    python generation_vllm_lora_not_quantized.py --modeldir ../$f/checkpoints/checkpoint-4450 --dataset ../datasets/generalization/clear/clear_identification.json --margintokens 1000
done
