from transformers import DataCollatorForSeq2Seq,Seq2SeqTrainingArguments, Seq2SeqTrainer, logging
import torch
from utils import plot_results,get_model_and_tokenizer,compute_metrics, load_data, MODELS_CONFIG
import evaluate

logging.set_verbosity_error()

metric = evaluate.load("sacrebleu")

device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
print(f"Using {device} device")

model, tokenizer = get_model_and_tokenizer(MODELS_CONFIG[1])
dataset = load_data(tokenizer, 0.0005, 0.06)
num_exemples = len(dataset["train"])

for learning_rate in [5e-3,5e-4,5e-5]:
    for grad_acc in [4,8,16]:
        torch.cuda.empty_cache()

        model, tokenizer = get_model_and_tokenizer(MODELS_CONFIG[1])

        # defreeze certains layers
        for param in model.parameters():
            param.requires_grad = False

        for param in model.decoder.cls.parameters():
            param.requires_grad = True

        for layer in model.decoder.bert.encoder.layer:
            for param in layer.crossattention.parameters():
                param.requires_grad = True

        data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model)

        batch_size = 32
        num_epochs = 10

        steps_per_epoch = num_exemples // (batch_size * grad_acc)

        ratio_step = int(steps_per_epoch * 0.01)
        logging_steps = int(steps_per_epoch * 0.001)
        logging_steps = max(logging_steps,1)
        args = Seq2SeqTrainingArguments(
            # logging_strategy="steps",
            # gradient_checkpointing=False,
            # optim="adamw_torch_fused",
            # torch_compile=True,
            learning_rate=learning_rate,

            lr_scheduler_type="constant",
            output_dir=f"bert2bert-{grad_acc}-{learning_rate}/model",
            log_level="error",
            # save_total_limit=2,
            eval_strategy="epoch", 
            eval_steps=ratio_step,
            # save_steps=ratio_step,
            # save_strategy="steps",
            logging_steps=logging_steps,
            per_device_train_batch_size=batch_size, 
            per_device_eval_batch_size=64,
            gradient_accumulation_steps=grad_acc,
            num_train_epochs=num_epochs,
            predict_with_generate=True,
            bf16=True,
            group_by_length=True,
            # load_best_model_at_end=True, 
            metric_for_best_model="bleu",
            greater_is_better=True,
        )

        trainer = Seq2SeqTrainer(
            model=model,
            args=args,
            train_dataset=dataset["train"],
            eval_dataset=dataset["test"],
            data_collator=data_collator,
            compute_metrics=lambda preds: compute_metrics(metric, preds, tokenizer),
        )

        trainer.train()

        history = trainer.state.log_history

        train_losses = [(x["epoch"],x['loss']) for x in history if 'loss' in x]
        valid_losses = [(x["epoch"],x['eval_loss']) for x in history if 'eval_loss' in x]
        bleu_score = [(x["epoch"],x['eval_bleu']) for x in history if 'eval_bleu' in x]
        # trainer.save_model(f"bert2bert-{grad_acc}-{learning_rate}/model")

        plot_results(train_losses,valid_losses,bleu_score,f"grid/bert2bert-{grad_acc}-{learning_rate}.png","Title")