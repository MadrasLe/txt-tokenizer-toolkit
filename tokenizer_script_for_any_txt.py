import os
import json
import gc
import argparse
from datetime import datetime
from itertools import chain

from datasets import Dataset, DatasetDict, Features, Sequence, Value, load_dataset
from transformers import AutoTokenizer

def parse_args():
    parser = argparse.ArgumentParser(description="Script para preparar pré-treino de LLM a partir de um .txt")
    parser.add_argument("--input_file", type=str, required=True, help="Caminho do arquivo .txt de entrada")
    parser.add_argument("--tokenizer", type=str, default="gpt2", help="Nome do tokenizer do Hugging Face (ex: gpt2, bert-base-uncased)")
    parser.add_argument("--chunk_size", type=int, default=512, help="Tamanho do chunk (context length)")
    parser.add_argument("--batch_size", type=int, default=6000, help="Batch size para processamento")
    parser.add_argument("--num_proc", type=int, default=min(os.cpu_count() or 2, 4), help="Número de processos paralelos")
    parser.add_argument("--seed", type=int, default=42, help="Seed para reprodução")
    parser.add_argument("--output_dir", type=str, default=None, help="Diretório de saída (opcional, padrão: tokenized_dataset_{tokenizer}_{timestamp})")
    return parser.parse_args()

def main():
    args = parse_args()

    # ===== CONFIG =====
    DATASET_PATH = args.input_file
    TOKENIZER_NAME = args.tokenizer
    SEED = args.seed
    CHUNK_SIZE = args.chunk_size
    NUM_PROC = args.num_proc
    BATCH_SIZE = args.batch_size

    RUN_TAG = datetime.now().strftime("%Y%m%dT%H%M%SZ")

    if args.output_dir:
        OUTPUT_DIR_DRIVE = args.output_dir
    else:
        OUTPUT_DIR_DRIVE = f"tokenized_dataset_{TOKENIZER_NAME}_{RUN_TAG}"

    # ===== CHECK =====
    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(f"ERRO: O arquivo {DATASET_PATH} não foi encontrado.")

    # ===== TOKENIZER =====
    print(f"--- Carregando tokenizer '{TOKENIZER_NAME}' do Hugging Face ---")
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    print(f"Tokenizer carregado. PAD ID: {tokenizer.pad_token_id}")

    # ===== LOAD TEXT =====
    print("\n--- Carregando arquivo de texto com load_dataset ---")
    raw = load_dataset("text", data_files=DATASET_PATH, split="train")
    print(f"Dataset carregado com {len(raw)} exemplos.")
    print(raw)

    # ===== MAP FUNCS =====
    def tokenize_function(examples):
        return tokenizer(
            examples["text"], truncation=False, padding=False,
            return_attention_mask=False, return_token_type_ids=False
        )

    def group_texts(examples):
        all_input_ids = []
        for ids in examples["input_ids"]:
            # Warning: Some tokenizers might define bos_token_id as None.
            # The user requested to document this in README, so we keep logic as is but be aware.
            bos = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []
            eos = [tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else []

            all_input_ids.extend(bos + ids + eos)

        concatenated_examples = {"input_ids": all_input_ids}
        total_length = (len(concatenated_examples["input_ids"]) // CHUNK_SIZE) * CHUNK_SIZE
        if total_length == 0:
            return {"input_ids": []}

        result = {
            "input_ids": [all_input_ids[i : i + CHUNK_SIZE] for i in range(0, total_length, CHUNK_SIZE)]
        }
        return result

    # ===== TOKENIZE & CHUNK =====
    print("\n--- Tokenizando (Map 1/2) ---")
    tokenized = raw.map(
        tokenize_function, batched=True, batch_size=BATCH_SIZE,
        num_proc=NUM_PROC, remove_columns=["text"]
    )
    del raw; gc.collect()

    print("\n--- Chunking (Map 2/2) ---")
    chunked = tokenized.map(
        group_texts, batched=True, batch_size=BATCH_SIZE,
        num_proc=NUM_PROC, remove_columns=tokenized.column_names
    )
    del tokenized; gc.collect()

    # ===== SPLIT & TYPES =====
    print("\n--- Split train/validation ---")
    dd_split = chunked.train_test_split(test_size=0.01, seed=SEED)
    del chunked; gc.collect()

    print("\n--- Fixando dtypes para int32 ---")
    features = Features({"input_ids": Sequence(Value("int32"))})
    dd = DatasetDict({
        "train": dd_split["train"].cast(features),
        "validation": dd_split["test"].cast(features),
    })

    print("\n--- Embaralhando train ---")
    dd["train"] = dd["train"].shuffle(seed=SEED)

    # ===== SAVE =====
    print(f"\n--- Salvando DatasetDict no Drive: {OUTPUT_DIR_DRIVE} ---")
    os.makedirs(OUTPUT_DIR_DRIVE, exist_ok=True)

    dd.save_to_disk(OUTPUT_DIR_DRIVE, max_shard_size="2GB")
    print("Salvo com sucesso.")

    # ===== MANIFEST =====
    print("\n--- Gravando manifest.json ---")
    manifest = {
        "tokenizer_name": TOKENIZER_NAME, "tokenizer_vocab_size": tokenizer.vocab_size,
        "special_tokens_used": {
            "unk_token": tokenizer.unk_token, "pad_token": tokenizer.pad_token,
            "bos_token": tokenizer.bos_token, "eos_token": tokenizer.eos_token,
        },
        "chunk_size": CHUNK_SIZE, "batch_size": BATCH_SIZE, "num_proc": NUM_PROC,
        "seed": SEED, "run_tag": RUN_TAG,
    }
    with open(os.path.join(OUTPUT_DIR_DRIVE, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print("Manifesto salvo.")

    # ===== CLEANUP =====
    print("\n--- Limpando caches e RAM ---")
    # Note: This can be dangerous. User asked to document it in README.
    os.system('rm -rf ~/.cache/huggingface/* 2>/dev/null || true')
    gc.collect()

    print("\n" + "="*60)
    print("PROCESSO 100% CONCLUÍDO")
    print(f"Dataset pronto em: {OUTPUT_DIR_DRIVE}")
    print("="*60)

if __name__ == "__main__":
    main()
