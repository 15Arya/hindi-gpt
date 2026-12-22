# Hindi GPT

A small GPT-style language model for Hindi, written from scratch in PyTorch. Given some Hindi text, it predicts the next token.

## How it works

`Hindi text → tokenizer → token IDs → transformer → next token`

| Folder | What it does |
|---|---|
| `partb/` | **Tokenizer:** byte-level BPE with 1,000 tokens |
| `parta/` | **Model:** transformer with 6 layers, 8 heads and about 5.2M parameters |
| `partc/` | **Training:** AdamW, learning rate warmup, early stopping |
| `data/` | Hindi text: 50,000 training lines and 5,000 validation lines |
| `tests/` | Tests for the tokenizer, model and dataset |

## How to run

```bash
pip install torch numpy

bash run_partb.sh                  # 1. Train the tokenizer
bash run_partc.sh --train-model    # 2. Train the model (GPU recommended)
python3 -m unittest                # Run the tests
```

The best model is saved to `partc/final_model/best_model.pt`.

## Results

Full training has not been run yet. The model is scored with perplexity and bits per character (BPC); lower is better for both.

## Improvements in this version

- **Faster tokenizer:** repeated words are encoded only once.
- **Checkpoints reload correctly:** a temporary mask is no longer saved with the model.
- **Dropout works:** the setting was previously ignored.
- **More accurate score:** a `<bos>` token lets the first token of each line be scored.
- **Tests** for all of the above.

## Credits

- Original implementation: [fcpratik](https://github.com/fcpratik/COL772-HindiLLM-2025MCS2096), as coursework for COL772
- Starter code and data: [COL772-HindiLLM](https://github.com/vasco95/COL772-HindiLLM)
- Improvements in this version: [15Arya](https://github.com/15Arya), with AI assistance
