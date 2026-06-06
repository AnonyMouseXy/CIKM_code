#!/bin/bash
#SBATCH --job-name=genL8r12              # nom du job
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
module load pytorch-gpu 
cd $WORK

cd CausallyReasoningLLMs/evaluation

BASIS=../results_per_model/Llama-3.1-8B-Instruct
EXPEPATH=$BASIS//ft_yes_or_no_simple2/qlora_12/exp1
MODELPATH=$EXPEPATH/2025-04-02_09-41-07
DATASETDIR=$BASIS/datasets_formatted/yes_or_no/simple2

#python generate_from_model_greedy_batched.py --modeldir $MODELPATH/model --outputdir $MODELPATH/evaluation/model --dataset $DATASETDIR --margintokens 20 --batchsize 32 #--quantized 4bit
cd masked_tokens_generation

python generate_from_model_greedy_batched_masked.py --modeldir ../../results_per_model/Llama-3.1-8B-Instruct/ft_yes_or_no_simple2/qlora_12/exp1/2025-04-02_09-41-07/model --outputdir ../../results_per_model/Llama-3.1-8B-Instruct/ft_yes_or_no_simple2/qlora_12/exp1/2025-04-02_09-41-07/evaluation/masked_tokens --dataset ../../datasets/yes_or_no/simple2/validation_yes_or_no_simple2.json --margintokens 0 --batchsize 40


