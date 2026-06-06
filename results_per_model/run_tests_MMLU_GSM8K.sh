#!/bin/bash
#SBATCH --job-name=ftL8r1s            # nom du job
#SBATCH --nodes=1                   # nombre de noeuds
#SBATCH --ntasks-per-node=1         # nombre de taches MPI par noeud
#SBATCH --hint=nomultithread        # réservation des cœurs physiques (pas d'hyperthreading)
#SBATCH --time=20:00:00             # temps d execution maximum demande (HH:MM:SS)
#SBATCH --output=MMLU_GSM8K_results.out          # nom du fichier de sortie
#SBATCH --error=MMLU_GSM8K_err.out         # nom du fichier d'erreur (ici en commun avec la sortie)
#SBATCH --gres=gpu:1
#SBATCH --account=nmt@h100
#SBATCH -C h100
#SBATCH --cpus-per-task=8
#SBATCH --mail-type=ALL

module purge 
module load arch/h100
module load vllm
export PATH=/linkhome/rech/genlig01/uqv98zv/.local/bin:$PATH
export HF_HOME="$WORK/my_HuggingFace"
export HF_HUB_OFFLINE=1
cd $WORK/CausallyReasoningLLMs/results_per_model

TASKS="mmlu_llama_high_school_mathematics,mmlu_llama_high_school_statistics,mmlu_llama_world_religions,mmlu_llama_sociology,mmlu_llama_high_school_geography,mmlu_llama_formal_logic"

# for MODELS in  "Llama-3.2-1B-Instruct ft_yes_or_no_simple2/qlora_12/exp1/2025-04-29_11-19-58 ft_CoT_steps_v2/qlora_12/exp1/2025-04-28_14-41-25" "Llama-3.2-3B-Instruct ft_yes_or_no_simple2/qlora_12/exp1/2025-04-29_11-20-56 ft_CoT_steps_v2/qlora_12/exp1/2025-04-28_14-51-22"; do
#     PRETRAINED=$(echo $MODELS | cut -d' ' -f1)
#     DA=$(echo $MODELS | cut -d' ' -f2)
#     RS=$(echo $MODELS | cut -d' ' -f3)
#     echo "Running lm-eval on $PRETRAINED"
#     lm_eval --model hf --model_args pretrained=$DSDIR/HuggingFace_Models/meta-llama/$PRETRAINED --tasks gsm8k_llama --device cuda:0 --batch_size auto
#     lm_eval --model hf --model_args pretrained=$DSDIR/HuggingFace_Models/meta-llama/$PRETRAINED,peft=$PRETRAINED/$DA/model --tasks gsm8k_llama --device cuda:0 --batch_size auto
#     lm_eval --model hf --model_args pretrained=$DSDIR/HuggingFace_Models/meta-llama/$PRETRAINED,peft=$PRETRAINED/$RS/model --tasks gsm8k_llama --device cuda:0 --batch_size auto
# done

for MODELS in  "Llama-3.2-1B-Instruct ft_yes_or_no_simple2/qlora_12/exp1/2025-04-29_11-19-58 ft_CoT_steps_v2/qlora_12/exp1/2025-04-28_14-41-25" "Llama-3.2-3B-Instruct ft_yes_or_no_simple2/qlora_12/exp1/2025-04-29_11-20-56 ft_CoT_steps_v2/qlora_12/exp1/2025-04-28_14-51-22"; do
    PRETRAINED=$(echo $MODELS | cut -d' ' -f1)
    DA=$(echo $MODELS | cut -d' ' -f2)
    RS=$(echo $MODELS | cut -d' ' -f3)
    echo "Running lm-eval on $PRETRAINED"
    lm_eval --model hf --model_args pretrained=$DSDIR/HuggingFace_Models/meta-llama/$PRETRAINED --tasks gsm8k_llama --device cuda:0 --batch_size 256 --apply_chat_template
    lm_eval --model hf --model_args pretrained=$DSDIR/HuggingFace_Models/meta-llama/$PRETRAINED,peft=$PRETRAINED/$DA/model --tasks gsm8k_llama --device cuda:0 --batch_size 256 --apply_chat_template
    lm_eval --model hf --model_args pretrained=$DSDIR/HuggingFace_Models/meta-llama/$PRETRAINED,peft=$PRETRAINED/$RS/model --tasks gsm8k_llama --device cuda:0 --batch_size 256 --apply_chat_template
done

for MODELS in "Llama-3.2-1B-Instruct ft_yes_or_no_simple2/qlora_12/exp1/2025-04-29_11-19-58 ft_CoT_steps_v2/qlora_12/exp1/2025-04-28_14-41-25" do
    PRETRAINED=$(echo $MODELS | cut -d' ' -f1)
    DA=$(echo $MODELS | cut -d' ' -f2)
    RS=$(echo $MODELS | cut -d' ' -f3)
    echo "Running lm-eval on $PRETRAINED"
    lm_eval --model hf --model_args pretrained=$DSDIR/HuggingFace_Models/meta-llama/$PRETRAINED --tasks $TASKS --device cuda:0 --batch_size 128 --apply_chat_template
    #lm_eval --model hf --model_args pretrained=$DSDIR/HuggingFace_Models/meta-llama/$PRETRAINED,peft=$PRETRAINED/$DA/model --tasks $TASKS --device cuda:0 --batch_size auto
    lm_eval --model hf --model_args pretrained=$DSDIR/HuggingFace_Models/meta-llama/$PRETRAINED,peft=$PRETRAINED/$RS/model --tasks $TASKS --device cuda:0 --batch_size 128 --apply_chat_template
done
