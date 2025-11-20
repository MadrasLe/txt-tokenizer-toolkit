# tokenizer_script_for_any_txt
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](./LICENSE)
![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white)
![Transformers](https://img.shields.io/badge/🤗-Transformers-orange)
![HF Datasets](https://img.shields.io/badge/🤗-Datasets-yellow)
![lang](https://img.shields.io/badge/lang-PT--BR-green?style=flat&logo=google-translate)

Script pra preparar **pré-treino de LLM** a partir de um `.txt`.

* Tokeniza com Hugging Face
* Concatena + adiciona `BOS/EOS`
* Corta em **chunks fixos** (`CHUNK_SIZE`)
* Salva **apenas `input_ids`** em **`int32`** (economiza disco) no formato `DatasetDict`
* Gera `train/validation` + `manifest.json`

> **Obs.:** não salva `attention_mask`/`token_type_ids` ou Labels.
> Para pré-treino, gere a máscara no **collate** do treino.

## Requisitos

Instale as dependências usando o arquivo `requirements.txt`:

```bash
pip install -r requirements.txt
```

Ou manualmente:

```bash
pip install -U datasets transformers
```

## Uso

O script agora aceita argumentos via linha de comando. Exemplo básico:

```bash
python tokenizer_script_for_any_txt.py --input_file dataset.txt
```

### Argumentos Disponíveis

| Argumento | Padrão | Descrição |
| :--- | :--- | :--- |
| `--input_file` | (Obrigatório) | Caminho do arquivo .txt de entrada. |
| `--tokenizer` | `gpt2` | Nome ou caminho do tokenizer Hugging Face. |
| `--chunk_size` | `512` | Tamanho do contexto (sequence length). |
| `--batch_size` | `6000` | Tamanho do batch para processamento. |
| `--output_dir` | `tokenized_dataset_...` | Pasta de saída customizada. |
| `--num_proc` | auto | Número de workers paralelos. |
| `--seed` | `42` | Seed aleatória. |

Exemplo completo:

```bash
python tokenizer_script_for_any_txt.py \
    --input_file dados_limpos.txt \
    --tokenizer bert-base-uncased \
    --chunk_size 1024 \
    --output_dir ./meu_dataset_tokenizado
```

Saída (exemplo):

```
meu_dataset_tokenizado/
  ├─ train/
  ├─ validation/
  └─ manifest.json
```

## ⚠️ Avisos Importantes

### Limpeza de Cache
O script executa `rm -rf ~/.cache/huggingface/*` ao final para liberar espaço. **Isso apaga todos os modelos e datasets cacheados na sua máquina.** Se estiver rodando localmente e quiser manter seus caches, comente essa linha no final do script.

### Tokens Especiais (BOS/EOS)
O script tenta adicionar `bos_token` e `eos_token` automaticamente.
*   Se o tokenizer não tiver esses tokens definidos (ex: alguns modelos BERT ou T5 podem variar), certifique-se de configurá-los ou esteja ciente de que eles não serão adicionados.
*   A ausência deles pode afetar o desempenho de modelos causais (GPT-style) se não for tratada.

## Dica (collate PyTorch)

```python
def collate(batch, pad_id):
    import torch
    ids = torch.tensor([b["input_ids"] for b in batch], dtype=torch.int32)
    attn = (ids != pad_id).to(torch.int64)
    return {"input_ids": ids.to(torch.int64), "attention_mask": attn, "labels": ids.to(torch.int64)}
```

## Licença

MIT.
