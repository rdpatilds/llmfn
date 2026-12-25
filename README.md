# llmfn: instruction fine-tuning GPT-2

Fine-tunes GPT-2 medium (355M) to follow instructions, using a GPT model written in plain PyTorch, then scores its answers with an LLM judge. It also collects GPT-4o answers to the same instructions and tests whether a better system prompt improves them.

The model and training code follow Sebastian Raschka's book *Build a Large Language Model (From Scratch)*; the script names match its chapters.

## Results

Average judge score (0-100) on the 110-entry test split:

| Model | Mean | Median | Scored 90+ |
|---|---:|---:|---:|
| GPT-2 medium, fine-tuned | 32.77 | 0 | 30 of 110 |
| GPT-4o, no system prompt | 99.87 | 100 | 110 of 110 |

The fine-tuned model has learned the response format, but it often gets facts and exact tasks wrong. Most of its answers score either 100 or close to 0.

GPT-4o on all 1,100 entries:

| Prompt | Mean | Scored 100 | Below 90 |
|---|---:|---:|---:|
| No system prompt | 98.87 | 1,047 | 27 |
| Revised system prompt | 99.26 | 1,060 | 18 |

Read these with some care:

- The result files don't record which judge model was used, so the scores may not all come from the same judge.
- The revised prompt was developed on entries from this same dataset, so its gain may not carry over to new instructions.
- With averages this close to 100, small differences may be judge noise.

### Training

Two epochs on 935 examples took 1.42 minutes on a CUDA GPU, with a peak of 7.69 GiB of GPU memory. Validation loss fell from 3.76 to about 0.66 and changed little during the second epoch. The full output is in `finetune.log`.

![Training and validation loss](loss-plot.png)

## Setup

```bash
git clone https://github.com/rdpatilds/llmfn.git
cd llmfn
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The code was run with Python 3.12. Training uses a CUDA GPU if there is one, and otherwise the CPU, which is much slower.

The scripts that call GPT-4o or the judge need an [OpenRouter](https://openrouter.ai) key in a `.env` file. These calls cost money. Training and chatting don't need a key.

```
OPENROUTER_API_KEY=your-key
```

## Usage

### Fine-tune and chat

```bash
python finetune.py
python chat.py
```

`finetune.py` downloads the GPT-2 weights into `gpt2/`, trains, saves `gpt2-medium355M-sft.pth` (about 1.7 GB) and writes the test-split answers to `instruction-data-with-response.json`. The weights are not in this repo, so run it before `chat.py`.

### Score the fine-tuned model

```bash
python judge.py
```

### Collect and score GPT-4o answers

The first two commands overwrite the committed result files. Add `--limit 10` to try them cheaply, with a different `--output` to keep the originals.

```bash
python generate_responses.py
python judge.py --input instruction-data-with-response-gpt4o.json --output judge-results-gpt4o.json
```

`judge.py --resume` keeps the scores already in the output file and judges only the rest. Run any script with `--help` for all options.

### Compare system prompts

`generate_responses_gpt4o.py` has three variants: `prompt` (the first system prompt), `working` (the same, plus a hidden reasoning field) and `revised` (a corrected version of the first).

```bash
python build_dev_set.py --output experiments/my-dev-set.json
python generate_responses_gpt4o.py --variant revised --input experiments/my-dev-set.json --output experiments/my-responses.json
python judge.py --input experiments/my-responses.json --output experiments/my-judged.json
```

To compare runs that have already been judged:

```bash
python compare_results.py experiments/baseline-353-judged.json experiments/revised-353-judged.json
```

## Files

| Path | Contents |
|---|---|
| `chapter03.py`, `chapter04.py`, `chapter05.py` | Attention, the GPT model, and training, text generation and weight loading |
| `gpt_download.py` | Downloads the GPT-2 weights |
| `instruction_data.py` | Dataset download, prompt format, splits and batching |
| `finetune.py`, `chat.py` | Fine-tuning, and an interactive prompt for the result |
| `openrouter.py` | OpenRouter client with retries |
| `generate_responses.py`, `generate_responses_gpt4o.py` | Collect answers without and with a system prompt |
| `judge.py` | Scores answers from 0 to 100 with a reason |
| `build_dev_set.py`, `compare_results.py` | Build a dev set and compare judged runs |
| `instruction-data*.json` | The dataset, and model answers to it |
| `judge-results*.json` | Judge scores and reasons |
| `experiments/` | Dev sets, answers and scores from the prompt experiments |

## Credits

The dataset, `gpt_download.py` and the approach come from [LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch) by Sebastian Raschka. `gpt_download.py` is under the Apache License 2.0, as noted in its header.
