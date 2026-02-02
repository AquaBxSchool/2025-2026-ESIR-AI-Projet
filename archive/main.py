# %%
from transformers import BertTokenizer, DataCollatorWithPadding,EncoderDecoderModel, DataCollatorForSeq2Seq
import torch
from datasets import load_dataset, Dataset,concatenate_datasets
from torch.utils.data import DataLoader
from utils import get_model_and_tokenizer,plot_results,compute_metrics
from tqdm import tqdm

device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
print(f"Using {device} device")

# %%

with torch.no_grad():
    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

try :
    model = EncoderDecoderModel.from_pretrained("./bert2bert")
except:
    model = EncoderDecoderModel.from_encoder_decoder_pretrained(
        "bert-base-uncased",
        "bert-base-uncased"
    )

model.config.decoder_start_token_id = tokenizer.cls_token_id
model.config.pad_token_id = tokenizer.pad_token_id
model.config.eos_token_id = tokenizer.sep_token_id
model.config.vocab_size = model.config.decoder.vocab_size
model.generation_config.decoder_start_token_id = tokenizer.cls_token_id
model.generation_config.pad_token_id = tokenizer.pad_token_id
model.generation_config.eos_token_id = tokenizer.sep_token_id
model = model.to(device)
# print(model)

# freeze layers
for param in model.parameters():
    param.requires_grad = False

for param in model.decoder.cls.parameters():
    param.requires_grad = True

for layer in model.decoder.bert.encoder.layer:
    for param in layer.crossattention.parameters():
        param.requires_grad = True

# %%
def process_bilingual_data(examples, tokenizer):
    model_inputs = tokenizer(examples["source"], truncation=True, max_length=128)
    labels = tokenizer(text_target=examples["target"], truncation=True, max_length=128)
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

def create_aligned_loader(tokenizer, split_def):
    ds_en,ds_fr = load_dataset("text",data_files={"en":"dataset/CCAligned.en-fr.en","fr":"dataset/CCAligned.en-fr.fr"}, split=split_def)
    ds_en = ds_en.rename_column("text", "source")
    ds_fr = ds_fr.rename_column("text", "target")

    ds_combined = concatenate_datasets([ds_en, ds_fr], axis=1)

    tokenized = ds_combined.map(
        lambda x: process_bilingual_data(x, tokenizer),
        batched=True,
        remove_columns=["source", "target"],
        num_proc=8
    )

    data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True)

    return DataLoader(tokenized, batch_size=64, collate_fn=data_collator, pin_memory=True, shuffle=True)

# Définition des fichiers
files_en = "dataset/CCAligned.en-fr.en"
files_fr = "dataset/CCAligned.en-fr.fr"

# %%
train_loader = create_aligned_loader(tokenizer, ['en[00%:20%]','fr[00%:20%]'])
valid_loader = create_aligned_loader(tokenizer, ['en[20%:40%]','fr[20%:40%]'])
test_loader  = create_aligned_loader(tokenizer, ['en[40%:]','fr[40%:]'])

# %%
torch.cuda.empty_cache()

# %%
num_epochs = 2
optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)

train_losses = []
valid_losses    = []

for epoch in range(num_epochs):
    model.train()
    total_loss = 0
    for i,batch in tqdm(enumerate(train_loader)):
        batch = batch.to(device)
        input_ids = batch["input_ids"]
        labels = batch["labels"]
        attention_mask = batch["attention_mask"]
        
        output = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)

        loss = output.loss
        optimizer.zero_grad()  
        loss.backward()        
        
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()       
        
        total_loss += loss.item()
    train_losses.append(total_loss)

    model.eval()
    total_loss = 0
    with torch.no_grad():
        for i,batch in tqdm(enumerate(valid_loader)):
            batch = batch.to(device)
            input_ids = batch["input_ids"]
            labels = batch["labels"]
            attention_mask = batch["attention_mask"]
            
            output = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)

            loss = output.loss
            total_loss += loss.item()

    valid_losses.append(total_loss)

model.save_pretrained("./bert2bert")

plot_results(train_losses,valid_losses,[],[],0,[],"Title")

# # %%
# model.eval()
# with torch.no_grad():
#     for batch in train_loader:
#         batch = batch.to(device)
#         input_ids = batch["input_ids"]
#         labels = batch["labels"]
#         attention_mask = batch["attention_mask"]

#         outputs = model.generate(input_ids=input_ids)

#         # Decode the output tokens to get the translated sentence
#         for input,output,label in zip(input_ids,outputs,labels) :
#             translated_text = tokenizer.decode(output, skip_special_tokens=True)
#             input_text = tokenizer.decode(input, skip_special_tokens=True)
#             real_text = tokenizer.decode(label, skip_special_tokens=True)
#             print(input_text)
#             print(real_text)
#             print(translated_text)
#             print("==========")

#         break

# %%
model.eval()
with torch.no_grad():
    input_text = "Plants create energy through a process known as"
    input_text = "Are you sure about that ?"
    input_text = "Hello, how are you ?"

    # Encode the input text
    inputs = tokenizer(input_text, return_tensors="pt", truncation=True, max_length=128).input_ids

    # Generate the translated output
    for output in model.generate(inputs.to(device)):
        translated_text = tokenizer.decode(output, skip_special_tokens=True)
        print("Translated text:", translated_text)
