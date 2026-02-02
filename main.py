from transformers import DataCollatorForSeq2Seq,Seq2SeqTrainingArguments, Seq2SeqTrainer, logging
import torch
from utils import plot_results,get_model_and_tokenizer,compute_metrics, load_data, MODELS_CONFIG
import evaluate

# on setup l'environment
logging.set_verbosity_error()
metric = evaluate.load("sacrebleu")
device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
print(f"Using {device} device")
torch.cuda.empty_cache()

# chargement du model, tokenizer et dataset
model, tokenizer = get_model_and_tokenizer(MODELS_CONFIG[1])
dataset = load_data(tokenizer, 0.2, 0.0005) # train : 0.1999 et test : 0.0001

# padding sur toutes les données en dynamique (le trainer va pad les données et grouper en fonction de la taille)
# exemple : imaginons les 32 premiers elements font max 32 tokens, alors il va pad jusqu'à 32 pour tout ce batch
data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model)

# settings généraux
batch_size = 32
grad_acc = 8
num_epochs = 4
num_exemples = len(dataset["train"])
learning_rate = 5e-5

# calcul pour faire le test tout les combiens de temps et les logs
steps_per_epoch = num_exemples // (batch_size * grad_acc)
ratio_step = int(steps_per_epoch * 0.01) # on va tester 100 fois le modèle par epoch
logging_step = int(steps_per_epoch * 0.001) # on va mesurer 1000 la training loss par epoch

args = Seq2SeqTrainingArguments(
    # logging_strategy="steps",
    # gradient_checkpointing=False,
    # optim="adamw_torch_fused",


    output_dir="bert2bert",

    # logging
    log_level="error",
    save_total_limit=2,
    eval_strategy="steps", 
    eval_steps=ratio_step,
    save_steps=ratio_step,
    save_strategy="steps",
    logging_steps=logging_step,

    # batch config
    per_device_train_batch_size=batch_size, 
    per_device_eval_batch_size=batch_size,
    gradient_accumulation_steps=grad_acc, # batchs virtuels en gros
    group_by_length=True, # on groupe les batchs par length

    bf16=True, # quantization
    lr_scheduler_type="linear", # diminue le LR ( de learning_rate à 0 )
    num_train_epochs=num_epochs, 
    torch_compile=True,
    learning_rate=learning_rate,
    
    # metrics
    predict_with_generate=True, # obligatoire pour le bleu
    load_best_model_at_end=True, # garde le meilleur
    metric_for_best_model="bleu", # clé qui a été défini dans la fonction compute_metrics
    greater_is_better=True, # garde le plus haut score de bleu
)

trainer = Seq2SeqTrainer(
    model=model,
    args=args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["test"],
    data_collator=data_collator,
    compute_metrics=lambda preds: compute_metrics(metric, preds, tokenizer),
)

# save le meilleur model
trainer.train()
trainer.save_model("bert2bert/model")

# save graph

history = trainer.state.log_history

train_losses = [(x["epoch"],x['loss']) for x in history if 'loss' in x]
valid_losses = [(x["epoch"],x['eval_loss']) for x in history if 'eval_loss' in x]
bleu_score = [(x["epoch"],x['eval_bleu']) for x in history if 'eval_bleu' in x]


plot_results(train_losses,valid_losses,bleu_score,"bert2bert/graph.png","Title")