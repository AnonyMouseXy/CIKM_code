#!/bin/bash
#SBATCH --job-name=genOOD
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --hint=nomultithread
#SBATCH --time=10:00:00
#SBATCH --output=genOOD.out
#SBATCH --error=genOOD.out
#SBATCH --gres=gpu:1
#SBATCH --account=nmt@h100
#SBATCH -C h100
#SBATCH --cpus-per-task=8
#SBATCH --mail-type=ALL

module purge
module load arch/h100
module load vllm
cd $WORK
cd CausallyReasoningLLMs/evaluation/OOD

python generate_the_finetuned_models_answers_on_OOD_datasets_vllm.py ../../datasets/OOD/serial_chains/train_serial_chains.jsonl
