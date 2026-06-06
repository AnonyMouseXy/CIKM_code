#!/bin/bash
#SBATCH --job-name=genL8r1s0              # nom du job
#SBATCH --nodes=1                   # nombre de noeuds
#SBATCH --ntasks-per-node=1         # nombre de taches MPI par noeud
#SBATCH --hint=nomultithread        # réservation des cœurs physiques (pas d'hyperthreading)
#SBATCH --time=10:00:00             # temps d execution maximum demande (HH:MM:SS)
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
source $WORK/llm_env_cu124/bin/activate
cd $WORK
cd CausallyReasoningLLMs/evaluation

BASIS=../results_per_model/Llama-3.1-8B-Instruct
EXPEPATH=$BASIS/ft_CoT_steps_v2/qlora_4bit_32/exp1
MODELPATH=$EXPEPATH/2025-03-04_18-07-30

# DATASETDIR=$BASIS/datasets_formatted/yes_or_no/simple2

# echo "generate from the model the yes or no "
# python generate_from_model_greedy.py --modeldir $MODELPATH/model --outputdir $MODELPATH/evaluation/model --dataset $DATASETDIR --maxsamples 100
# echo "model generated"


DATASETDIR=$BASIS/datasets_formatted/CoT/steps_v2

echo "generate from the model the values "
#python generate_from_model_greedy_batched.py --modeldir $MODELPATH/model --outputdir $MODELPATH/evaluation/model --dataset $DATASETDIR --maxsamples 64 --batchsize 32 --quantized 4bit --margintokens 30
#python generate_from_model_greedy_batched.py --modeldir $MODELPATH/model --outputdir $MODELPATH/evaluation/model --dataset $DATASETDIR/validation_CoT_steps_v2.json  --batchsize 32 --quantized 4bit
python generate_from_model_greedy_batched.py --modeldir $MODELPATH/model --outputdir $MODELPATH/evaluation/model --dataset $DATASETDIR/train_CoT_steps_v2.json  --batchsize 32 --quantized 4bit --maxsamples 1000
python generate_from_model_greedy_batched.py --modeldir $MODELPATH/model --outputdir $MODELPATH/evaluation/model --dataset $DATASETDIR/test_CoT_steps_v2.json  --batchsize 32 --quantized 4bit 
echo "model generated"

# for checkpoint in $MODELPATH/checkpoints/*
# do 
# num=$(basename $checkpoint)
# echo "generating $num"
# python generate_from_model_greedy.py --modeldir $checkpoint --outputdir $MODELPATH/evaluation/$num --dataset $DATASETDIR/test_CoT_steps_v2.json --maxsamples 8
# done 

# python generate_from_model_greedy_batched.py --modeldir $MODELPATH/model --outputdir tmp --dataset $DATASETDIR/test_CoT_steps_v2.json --maxsamples 80
