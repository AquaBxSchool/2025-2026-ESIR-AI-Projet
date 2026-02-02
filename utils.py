import numpy as np
import matplotlib.pyplot as plt
from transformers import (
    AutoTokenizer,
    EncoderDecoderModel,
    EncoderDecoderModel,
    AutoModelForSeq2SeqLM,
)
from datasets import load_dataset, concatenate_datasets

# taille du contexte
max_length = 128

# on voulait faire plusieurs modèles, pas eu le temps
MODELS_CONFIG = [
    {"name": "t5-small", "checkpoint": "t5-small", "type": "seq2seq", "prefix": ""},
    {
        "name": "bert2bert-multilingual",
        "encoder": "bert-base-multilingual-cased",
        "decoder": "bert-base-multilingual-cased",
        "type": "encoder-decoder",
        "prefix": "",
    },
    {
        "name": "marian-mt",
        "checkpoint": "Helsinki-NLP/opus-mt-en-fr",
        "type": "seq2seq",
        "prefix": "",
    },
]


# en prenant un paramètre des configs dispos, on retourne le tokenizer et le model
def get_model_and_tokenizer(config):
    print(f"\n--- Loading {config['name']} ---")

    if config["type"] == "encoder-decoder":
        tokenizer = AutoTokenizer.from_pretrained(config["encoder"])
        tokenizer.bos_token = tokenizer.cls_token
        tokenizer.eos_token = tokenizer.sep_token

        model = EncoderDecoderModel.from_encoder_decoder_pretrained(
            config["encoder"], config["decoder"]
        )

        model.config.decoder_start_token_id = tokenizer.cls_token_id
        model.config.pad_token_id = tokenizer.pad_token_id
        model.config.vocab_size = len(tokenizer)
        model.config.eos_token_id = tokenizer.sep_token_id

        model.generation_config.decoder_start_token_id = tokenizer.cls_token_id
        model.generation_config.pad_token_id = tokenizer.pad_token_id
        model.generation_config.eos_token_id = tokenizer.sep_token_id
        model.generation_config.min_length = 5
        model.generation_config.length_penalty = 2.0
        model.generation_config.num_beams = 4
        model.generation_config.no_repeat_ngram_size = 3

        # freeze l'encoder
        for param in model.encoder.parameters():
            param.requires_grad = False

        # # defreeze certains layers
        # for param in model.parameters():
        #     param.requires_grad = False

        # for param in model.decoder.cls.parameters():
        #     param.requires_grad = True

        # for layer in model.decoder.bert.encoder.layer:
        #     for param in layer.crossattention.parameters():
        #         param.requires_grad = True

    elif config["type"] == "pretrained":
        tokenizer = AutoTokenizer.from_pretrained(config["tokenizer"])
        model = AutoModelForSeq2SeqLM.from_pretrained(config["model"])
    else:
        tokenizer = AutoTokenizer.from_pretrained(config["checkpoint"])
        model = AutoModelForSeq2SeqLM.from_pretrained(config["checkpoint"])

    return model, tokenizer


# code en provenance d'huggingface qui va calculer le bleu score entre la traduction du modèle et la véritable traduction
def compute_metrics(metric, eval_preds, tokenizer):
    preds, labels = eval_preds
    # In case the model returns more than the prediction logits
    if isinstance(preds, tuple):
        preds = preds[0]

    preds = np.where(preds != -100, preds, tokenizer.pad_token_id)
    decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)

    # Replace -100s in the labels as we can't decode them
    labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

    # Some simple post-processing
    decoded_preds = [pred.strip() for pred in decoded_preds]
    decoded_labels = [[label.strip()] for label in decoded_labels]

    result = metric.compute(predictions=decoded_preds, references=decoded_labels)
    return {"bleu": result["score"]}

# fonction qui affiche la train loss, la test loss et le bleu score du modèle
def plot_results(train_losses, test_losses, bleu_score, directory, title="Results"):
    fig, axs = plt.subplots(1, 3, figsize=(15, 5))

    # fig.suptitle(f"{title}\nTraining Time: {elapsed_time}s\nAccuracy Valid: {accuracy_valid}")

    train_x, train_y = zip(*train_losses)
    test_x, test_y = zip(*test_losses)
    bleu_x, bleu_y = zip(*bleu_score)

    axs[0].plot(train_x, train_y, label="Train Loss")
    axs[0].set_title("Train Loss")
    axs[0].set_xlabel("Epochs")
    axs[0].set_ylabel("Loss")
    axs[0].legend()

    axs[1].plot(test_x, test_y, label="Test Loss")
    axs[1].set_title("Test Loss")
    axs[1].set_xlabel("Epochs")
    axs[1].set_ylabel("Loss")
    axs[1].legend()

    axs[2].plot(bleu_x, bleu_y, label="Test Bleu")
    axs[2].set_title("Bleu")
    axs[2].set_xlabel("Epochs")
    axs[2].set_ylabel("Bleu")
    axs[2].legend()

    # idx_max = int(np.argmax(train_acc))
    # val_max = train_acc[idx_max]

    # plt.scatter(idx_max, val_max)
    # plt.annotate(((idx_max, val_max)), xy=(idx_max, val_max))

    # idx_max = int(np.argmax(test_acc))
    # val_max = test_acc[idx_max]

    # plt.scatter(idx_max, val_max)
    # plt.annotate(((idx_max, val_max)), xy=(idx_max, val_max))

    plt.tight_layout()
    plt.savefig(directory)


def load_data(tokenizer, percent, split):
    """
    Chargement du dataset
    
    :param tokenizer: le tokenizer utilisé par le modèle
    :param percent: le pourcentage du dataset qu'on retient (genre 20% par exemple)
    :param split: le pourcentage que l'on alloue au test set (par exemple 5% de test parmis les 20% du dessus)
    """
    ds_en = load_dataset(
        "text",
        data_files={"train": "dataset/CCAligned.en-fr.en"},
        split=f"train[0:100%]",
    )
    ds_fr = load_dataset(
        "text",
        data_files={"train": "dataset/CCAligned.en-fr.fr"},
        split=f"train[0:100%]",
    )
    dataset = concatenate_datasets(
        [ds_en.rename_column("text", "source"), ds_fr.rename_column("text", "target")],
        axis=1,
    )

    # on split le dataset
    dataset = dataset.train_test_split(train_size=percent)["train"]
    dataset = dataset.train_test_split(test_size=split)

    def preprocess_function(examples):
        inputs = [ex for ex in examples["source"]]
        targets = examples["target"]

        model_inputs = tokenizer(inputs, max_length=max_length, truncation=True)
        labels = tokenizer(text_target=targets, max_length=max_length, truncation=True)
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    # on tokenize chaque paire 
    tokenized_datasets = dataset.map(
        preprocess_function,
        batched=True,
        num_proc=16,
        remove_columns=dataset["train"].column_names,
        desc="Tokenizing data",
    )

    return tokenized_datasets
