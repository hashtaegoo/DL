# import
from collections import defaultdict
from math import exp

import torch
from torch.optim import AdamW
from torch.nn.utils import clip_grad_norm_
from transformers import get_cosine_with_min_lr_schedule_with_warmup_lr_rate
from dataset import NanoGPTDataset, BatchCollator
from torch.utils.data import DataLoader
from datasets import load_dataset
from tokenizers import Tokenizer
from gpt_model import NanoGPT
from configs import ModelConfig, PretrainConfig, TokenizerConfig, PretrainDatasetConfig
from loguru import logger 

# evaluate
def evaluate(
    model: NanoGPT, 
    valid_loader: DataLoader, 
    criterion: torch.nn.Module, 
    device: torch.device
):
    avg_loss = torch.tensor(0.0, device=device)
    num_data = 0

    with torch.inference_mode():
        for input_ids, label_ids in valid_loader:
            input_ids = input_ids.to(device)
            label_ids = label_ids.to(device)

            batch_size ,seq_len = input_ids.shape
            num_pad_tokens += (label_ids != model.pad_token_id).sum()

            # (batch_size, seq_len, vocab_size)
            with torch.autocast(device=device, dtype=torch.bfloat16):
                logits = model(input_ids)
                loss = criterion(
                    logits.to(batch_size*seq_len, -1), label_ids.view(batch_size*seq_len)
                )
            avg_loss += loss

    avg_loss = (avg_loss / num_pad_tokens).item()
    return avg_loss

# train
def train(
        model: NanoGPT,
        train_loader: DataLoader,
        valid_loader: DataLoader,
        criterion: torch.nn.Module,
        optimizer: AdamW,
        scheduler,
        device: torch.device,
        pretrain_config: PretrainConfig,
):
    model.eval()
    eval_loss = evaluate(model, valid_loader, criterion, device)
    ppl = exp(eval_loss)
    logger.info(f"[Eval] Initial loss: {eval_loss:.4f}")

    model.train()
    step = 0
    avg_loss = torch.tensor(0.0, device=device)

    for input_ids, label_ids in train_loader:
        input_ids = input_ids.to(device)
        label_ids = label_ids.to(device)
        batch_size, seq_len = input_ids.shape

        with torch.autocast(device, torch.bfloat16):
            non_pad_tokens = (label_ids != model.pad_token_id).sum()
            logits = model(input_ids)
            loss = criterion(logits.view(batch_size*seq_len, -1), label_ids.view(-1))
            loss /= non_pad_tokens

        avg_loss += loss.detach()

        loss.backward()
        clip_grad_norm_(model.parameters(), pretrain_config.max_grad_norm)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        step += 1

        if step % 50 == 0:
            # 학습 로깅
            avg_loss /= 50
            logger.info(f"[Train] {step} steps - Loss: {avg_loss.item(): .4f}")
            avg_loss.zero_()


        if step % 200 == 0:
            # evaluate
            eval_loss = evaluate(model, valid_loader, criterion, device)
            logger.info(f"[Eval] {step} steps - Loss: {eval_loss.item(): .4f}")

        if step % 2000 == 0:
            # 모델 체크포인트 저장
            logger.info(f"Save model at {step} steps")
            torch.save(model.state_dict(), f"models/{step}_steps.pt")

if __name__ == "__main__":
    # config
    model_config = ModelConfig()
    data_config = PretrainDatasetConfig()
    tokenizer_config = TokenizerConfig()
    pretrain_config = PretrainConfig()

    tokenizer = Tokenizer.from_file("models/tokenizer.json")
    pad_token_id = tokenizer.token_to_id(tokenizer_config.pad_token)
    bos_token_id = tokenizer.token_to_id(tokenizer_config.bos_token)
    eos_token_id = tokenizer.token_to_id(tokenizer_config.eos_token)

    # dataset load => dataset, dataloader
    dataset = load_dataset(data_config.dataset_name, name=data_config.subset, split="train")
    valid_data_size = PretrainConfig.valid_data_size
    train_data_size = len(dataset) - valid_data_size
    dataset = dataset.shuffle(pretrain_config.seed)
    train_data = dataset.select(range(train_data_size))
    valid_data = dataset.select(range(train_data_size, len(dataset)))

    def process_data(batch):
        outputs = defaultdict(list) 
        
        encode_results = tokenizer.encode_batch(batch["text"])
        for result in encode_results:
            token_ids = [bos_token_id] + result.ids + [eos_token_id]
            token_ids = token_ids[:pretrain_config.max_length + 1]
            
            input_ids = token_ids[:-1]
            label_ids = token_ids[1:]
            length = len(input_ids)

            if length < pretrain_config.min_length:
                continue

            outputs["input_ids"].append(input_ids)
            outputs["label_ids"].append(label_ids)
            outputs["length"].append(length)

        return outputs        

    train_data = train_data.map(
        process_data, 
        batched=True, 
        batch_size=256,
        remove_columns=train_data.column_names,
        num_proc=8,
    )

    valid_data = valid_data.map(
            process_data, 
            batched=True, 
            batch_size=256,
            remove_columns=train_data.column_names,
            num_proc=8,
    )
    train_dataset = NanoGPTDataset(train_data)
    valid_dataset = NanoGPTDataset(valid_data)
    logger.info(
        f"Train dataset size: {len(train_dataset)}, Valid dataset size: {len(valid_dataset)}"
    )

    train_loader = DataLoader(
        train_dataset,
        pretrain_config.train_batch_size,
        shuffle=True,
        collate_fn=BatchCollator(pad_token_id),
        drop_last=True,
        pin_memory=True,
        num_workers=8,
    )
    valid_loader = DataLoader(
        valid_dataset,
        pretrain_config.valid_batch_size,
        shuffle=False,
        collate_fn=BatchCollator(pad_token_id),
        drop_last=True,
        pin_memory=True,
        num_workers=8,
    )
    logger.info(f"Train loader: {len(train_loader)}, Valid loader: {len(valid_loader)}")

    # model load => optimizer, scheduler
    device = torch.device("cuda")
    model = NanoGPT(
        pad_token_id,
        model_config.vocab_size,
        hidden_size=model_config.hidden_size,
        intermediate_size=model_config.intermediate_size,
        num_hidden_layers=model_config.num_hidden_layers,
        num_attention_heads=model_config.num_attention_heads,
        rms_norm_eps=model_config.rms_norm_eps
    ).to(device)
    logger.info(
        f"Total number of parameters: {sum(p.numel() for p in model.parameters())}"
    )
    if pretrain_config.gradient_checkpointing:
        model.enable_gradient_checkpointing()

    # optimizer, scheduler
    optimizer = AdamW(
        model.parameters(), 
        lr=pretrain_config.learning_rate, 
        weight_decay=pretrain_config.weight_decay
    )
    total_train_steps = len(train_loader) 
    scheduler = get_cosine_with_min_lr_schedule_with_warmup_lr_rate(
        optimizer,
        num_warmup_steps=pretrain_config.warmup_steps,
        num_training_steps=total_train_steps,
        min_lr=pretrain_config.min_lr
    )

    criterion = torch.nn.CrossEntropyLoss(ignore_index=pad_token_id, reduction="sum")
    
    # train
    train()
    
    # model save

    #gradient accumulation?