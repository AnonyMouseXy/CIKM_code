#!/bin/bash
#SBATCH --job-name=genL8r12              # nom du job
#SBATCH --nodes=1                   # nombre de noeuds
#SBATCH --ntasks-per-node=1         # nombre de taches MPI par noeud
#SBATCH --hint=nomultithread        # réservation des cœurs physiques (pas d'hyperthreading)
#SBATCH --time=2:00:00             # temps d execution maximum demande (HH:MM:SS)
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
source llm_env_cu124/bin/activate

cd CausallyReasoningLLMs/evaluation

BASIS=../results_per_model/Llama-3.1-8B-Instruct
EXPEPATH=$BASIS//ft_yes_or_no_simple2/qlora_4bit_12/exp1
MODELPATH=$EXPEPATH/2025-02-24_18-11-38
DATASETDIR=$BASIS/datasets_formatted/yes_or_no/simple2

python generate_from_model_greedy_batched.py --modeldir $MODELPATH/model --outputdir $MODELPATH/evaluation/model --dataset $DATASETDIR --margintokens 10 --batchsize 64 --quantized 4bit


#python generate_from_model_greedy.py --modeldir $MODELPATH/model --outputdir $MODELPATH/evaluation/model --dataset $DATASETDIR --maxnewtokens 50 --maxsamples 500
#python generate_from_model_greedy.py --modeldir $MODELPATH/model --outputdir $MODELPATH/evaluation/model/train_yes_or_no_simple2.json --dataset $DATASETDIR --maxnewtokens 50 --maxsamples 500
# for checkpoint in $MODELPATH/checkpoints/*
# do 
# python generate_from_model_greedy.py --modeldir $checkpoint --outputdir $checkpoint/eval --dataset $DATASETDIR/test_yes_or_no_simple2.json --maxsamples 100
# done 
