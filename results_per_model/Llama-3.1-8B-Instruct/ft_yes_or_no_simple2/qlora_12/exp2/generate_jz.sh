#!/bin/bash
#SBATCH --job-name=genL8r12b              # nom du job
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
EXPEPATH=$BASIS//ft_yes_or_no_simple2/qlora_12/exp2
MODELPATH=$EXPEPATH/2025-04-02_14-54-02
DATASETDIR=$BASIS/datasets_formatted/yes_or_no/simple2

#python generate_from_model_greedy_batched.py --modeldir $MODELPATH/model --outputdir $MODELPATH/evaluation/model --dataset $DATASETDIR --margintokens 20 --batchsize 32
python generate_from_model_greedy_batched.py --modeldir $MODELPATH/checkpoints/checkpoint-10230 --outputdir $MODELPATH/evaluation/checkpoint-10230 --dataset $DATASETDIR/train_yes_or_no_simple2.json --margintokens 20 --batchsize 32 --maxsamples 100 

