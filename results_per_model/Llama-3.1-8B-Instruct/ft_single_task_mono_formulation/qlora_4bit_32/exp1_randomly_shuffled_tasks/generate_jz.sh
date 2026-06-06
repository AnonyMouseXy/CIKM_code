#!/bin/bash
#SBATCH --job-name=genL8r1s2              # nom du job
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
EXPEPATH=$BASIS/ft_single_task_mono_formulation/qlora_4bit_32/exp1_randomly_shuffled_tasks
MODELPATH=$EXPEPATH/2025-03-21_11-17-40


DATASETDIR=$BASIS/datasets_formatted/task_by_task/single_task_mono_formulation

for split in test validation; do 
    echo $split
    for datafile in $DATASETDIR/$split*; do
        echo $datafile
        python generate_from_model_greedy_batched.py --modeldir $MODELPATH/model --outputdir $MODELPATH/evaluation/model/single_task_mono_formulation --dataset $datafile  --batchsize 32 --quantized 4bit --margintokens 30
    done
done

 
