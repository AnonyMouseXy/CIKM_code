#!/bin/bash
#SBATCH --job-name=genL1v4              # nom du job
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
cd CausallyReasoningLLMs

MODEL=Llama-3.2-1B-Instruct/ft_CoT_steps_v4/qlora_12/exp1/2025-09-29_18-37-23

cd evaluation
python generation_vllm_lora_not_quantized.py --model ../results_per_model/$MODEL/model --dataset ../datasets/CoT/steps_v4/validation_CoT_steps_v4.json --margintokens 30 

cd ../explanation/predict_the_missing_pieces
python predict_the_question_from_text.py --dataset ../../datasets/CoT/steps_v4/validation_CoT_steps_v4.json --margintokens 30 --modeldir ../../results_per_model/$MODEL/model 

cd ../../evaluation/masked_tokens_generation
python generate_from_model_greedy_batched_masked.py --modeldir ../../results_per_model/$MODEL/model --outputdir ../../results_per_model/$MODEL/evaluation/masked_tokens --dataset ../../datasets/CoT/steps_v4/validation_CoT_steps_v4.json --margintokens 30 --batchsize 8