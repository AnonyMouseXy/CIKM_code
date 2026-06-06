#!/bin/bash
#SBATCH --job-name=gen12valid              # nom du job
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
cd CausallyReasoningLLMs/evaluation/evolution_of_the_training/yes_or_no

BASIS=../results_per_model/Llama-3.1-8B-Instruct
EXPEPATH=$BASIS/ft_CoT_steps_v2/qlora_12/exp1
MODELPATH=$EXPEPATH/2025-04-10_19-24-47

DATASETDIR=../../../datasets/CoT/steps_v2


python evolution_of_yes_or_no.py --modeldir ../../$MODELPATH --dataset $DATASETDIR/validation_CoT_steps_v2.json --maxsamples 3


echo "generate from the model the values "
#python generate_from_model_greedy_batched.py --modeldir $MODELPATH/model --outputdir $MODELPATH/evaluation/model --dataset $DATASETDIR --maxsamples 64 --batchsize 32 --quantized 4bit --margintokens 30
#python generate_from_model_greedy_batched.py --modeldir $MODELPATH/model --outputdir $MODELPATH/evaluation/model --dataset $DATASETDIR/validation_CoT_steps_v2.json  --batchsize 2 --margintokens 30
#python generate_from_model_greedy_batched.py --modeldir $MODELPATH/model --outputdir $MODELPATH/evaluation/model --dataset $DATASETDIR/test_CoT_steps_v2.json  --batchsize 16  --margintokens 30
#python generate_from_model_greedy_batched.py --modeldir $MODELPATH/model --outputdir $MODELPATH/evaluation/model --dataset $DATASETDIR/train_CoT_steps_v2.json  --batchsize 16  --maxsamples 1000 --margintokens 30

echo "model generated"
