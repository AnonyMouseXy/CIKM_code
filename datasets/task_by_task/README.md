
# Single task mono formulation 
Ce dataset a été construit dans le git CausalReasoningData grâce au fichier:
python create_train_test_validation_per_task.py --taskname $TASKNAME --outputdatasetdir dataset_v3

où $TASKNAME est dans C1_describe_causal_graph, ...

Pour C1, les données n'ont pas pu être stratifiées correctement, par manque de données d'où le try except. 

Pour les fonctions qui nécessitaient le raisonnement, on a enlever des valeurs du df_merge

je n'ai pas implémenté la C8 pcq pas assez de méthodologies proposées

