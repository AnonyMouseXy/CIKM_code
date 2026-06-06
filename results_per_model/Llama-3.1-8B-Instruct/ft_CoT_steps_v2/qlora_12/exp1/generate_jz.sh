#!/bin/bash
#SBATCH --job-name=genL8valid              # nom du job
#SBATCH --nodes=1                   # nombre de noeuds
#SBATCH --ntasks-per-node=1         # nombre de taches MPI par noeud
#SBATCH --hint=nomultithread        # réservation des cœurs physiques (pas d'hyperthreading)
#SBATCH --time=02:00:00             # temps d execution maximum demande (HH:MM:SS)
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
cd CausallyReasoningLLMs/evaluation

BASIS=../results_per_model/Llama-3.1-8B-Instruct
EXPEPATH=$BASIS/ft_CoT_steps_v2/qlora_12/exp1
MODELPATH=$EXPEPATH/2025-04-10_19-24-47

DATASETDIR=$BASIS/datasets_formatted/CoT/steps_v2

MODEL=$EXPEPATH
for DATE in 2025-04-10_19-24-47 2025-04-07_18-14-19
do
echo "generating $DATE"
python generation_vllm_lora_not_quantized.py  --modeldir $MODEL/$DATE/checkpoints/checkpoint-890 --dataset ../datasets/CoT/steps_v2/validation_CoT_steps_v2.json 
python generation_vllm_lora_not_quantized.py  --modeldir $MODEL/$DATE/checkpoints/checkpoint-890 --dataset ../datasets/CoT/counterfactuals/Llama-3_validation
python generation_vllm_lora_not_quantized.py  --modeldir $MODEL/$DATE/checkpoints/checkpoint-890 --dataset ../datasets/generalization/clear/clear_identification.json
done 

DATE=2025-04-07_18-14-19
echo "generate the model"
python generation_vllm_lora_not_quantized.py  --modeldir $MODEL/$DATE/model --dataset ../datasets/CoT/steps_v2/validation_CoT_steps_v2.json 
python generation_vllm_lora_not_quantized.py  --modeldir $MODEL/$DATE/model --dataset ../datasets/generalization/clear/clear_identification.json


#python generation_vllm_lora_not_quantized_on_all_checkpoints.py --modeldir $MODELPATH --dataset $DATASETDIR/validation_CoT_steps_v2.json --margintokens 200


echo "generate from the model the values "
#python generate_from_model_greedy_batched.py --modeldir $MODELPATH/model --outputdir $MODELPATH/evaluation/model --dataset $DATASETDIR --maxsamples 64 --batchsize 32 --quantized 4bit --margintokens 30
#python generate_from_model_greedy_batched.py --modeldir $MODELPATH/model --outputdir $MODELPATH/evaluation/model --dataset $DATASETDIR/validation_CoT_steps_v2.json  --batchsize 2 --margintokens 30
#python generate_from_model_greedy_batched.py --modeldir $MODELPATH/model --outputdir $MODELPATH/evaluation/model --dataset $DATASETDIR/test_CoT_steps_v2.json  --batchsize 16  --margintokens 30
#python generate_from_model_greedy_batched.py --modeldir $MODELPATH/model --outputdir $MODELPATH/evaluation/model --dataset $DATASETDIR/train_CoT_steps_v2.json  --batchsize 16  --maxsamples 1000 --margintokens 30

echo "model generated"
