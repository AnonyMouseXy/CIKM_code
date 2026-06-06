#!/bin/bash
#SBATCH --job-name=genL8r1s0              # nom du job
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
source $WORK/llm_env_cu124/bin/activate
cd $WORK
cd CausallyReasoningLLMs/evaluation

BASIS=../results_per_model/Llama-3.1-8B-Instruct
EXPEPATH=$BASIS/ft_CoT_steps_v0/qlora_4bit_32/exp1
MODELPATH=$EXPEPATH/2025-03-03_16-20-41
DATASETDIR=$BASIS/datasets_formatted/yes_or_no/simple2

echo "generate fromthe model"
#python generate_from_model_greedy.py --modeldir $MODELPATH/model --outputdir $MODELPATH/evaluation/model --dataset $DATASETDIR --maxnewtokens 100 --maxsamples 100
echo "model generated"

for checkpoint in $MODELPATH/checkpoints/*
do 
num=$(basename $checkpoint)
echo "generating $num"
python generate_from_model_greedy.py --modeldir $checkpoint --outputdir $MODELPATH/evaluation/$num --dataset $DATASETDIR/test_yes_or_no_simple2.json --maxsamples 20
done 
