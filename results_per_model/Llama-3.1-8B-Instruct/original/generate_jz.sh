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
DATASETDIR=$BASIS/datasets_formatted/yes_or_no/simple2

MODELPATH=/lustre/fsmisc/dataset/HuggingFace_Models/meta-llama/Llama-3.1-8B-Instruct
OUTPUTDIR=$BASIS/original

echo "generate from the model"
python generate_from_model_greedy.py --modeldir $MODELPATH --outputdir $OUTPUTDIR  --dataset $DATASETDIR --maxnewtokens 30 --maxsamples 100
echo "model generated"

