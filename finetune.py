import json
import re
import time
from functools import partial

import tiktoken
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from chapter04 import GPTModel
from chapter05 import (
    calc_loss_loader,
    generate,
    load_weights_into_gpt,
    plot_losses,
    text_to_token_ids,
    token_ids_to_text,
    train_model_simple,
)
from gpt_download import download_and_load_gpt2
from instruction_data import (
    DATA_URL,
    InstructionDataset,
    custom_collate_fn,
    download_and_load_file,
    format_input,
    split_data,
)

CHOOSE_MODEL = "gpt2-medium (355M)"
BASE_CONFIG = {
    "vocab_size": 50257,
    "context_length": 1024,
    "drop_rate": 0.0,
    "qkv_bias": True,
}
MODEL_CONFIGS = {
    "gpt2-small (124M)": {"emb_dim": 768, "n_layers": 12, "n_heads": 12},
    "gpt2-medium (355M)": {"emb_dim": 1024, "n_layers": 24, "n_heads": 16},
    "gpt2-large (774M)": {"emb_dim": 1280, "n_layers": 36, "n_heads": 20},
    "gpt2-xl (1558M)": {"emb_dim": 1600, "n_layers": 48, "n_heads": 25},
}
BASE_CONFIG.update(MODEL_CONFIGS[CHOOSE_MODEL])


def section(title):
    print(f"\n===== {title} =====", flush=True)


def respond(model, entry, tokenizer, device, max_new_tokens=256):
    input_text = format_input(entry)
    token_ids = generate(
        model=model,
        idx=text_to_token_ids(input_text, tokenizer).to(device),
        max_new_tokens=max_new_tokens,
        context_size=BASE_CONFIG["context_length"],
        eos_id=50256,
    )
    generated_text = token_ids_to_text(token_ids, tokenizer)
    return generated_text[len(input_text):].replace("### Response:", "").strip()


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    tokenizer = tiktoken.get_encoding("gpt2")

    section("7.2 Dataset")
    data = download_and_load_file("instruction-data.json", DATA_URL)
    train_data, val_data, test_data = split_data(data)
    print("Number of entries:", len(data))
    print("Train / val / test:", len(train_data), len(val_data), len(test_data))

    section("7.3 Collate function check")
    inputs, targets = custom_collate_fn(([0, 1, 2, 3, 4], [5, 6], [7, 8, 9]))
    print(inputs)
    print(targets)

    section("7.4 Data loaders")
    collate = partial(custom_collate_fn, device=device, allowed_max_length=1024)
    torch.manual_seed(123)
    train_loader = DataLoader(
        InstructionDataset(train_data, tokenizer), batch_size=8,
        collate_fn=collate, shuffle=True, drop_last=True)
    val_loader = DataLoader(
        InstructionDataset(val_data, tokenizer), batch_size=8,
        collate_fn=collate, shuffle=False, drop_last=False)
    print("Train batches:", len(train_loader), "| Val batches:", len(val_loader))

    section(f"7.5 Loading {CHOOSE_MODEL}")
    model_size = CHOOSE_MODEL.split(" ")[-1].lstrip("(").rstrip(")")
    _, params = download_and_load_gpt2(model_size=model_size, models_dir="gpt2")
    model = GPTModel(BASE_CONFIG)
    load_weights_into_gpt(model, params)
    del params
    model.eval()
    model.to(device)

    print("Prompt:", val_data[0]["instruction"])
    print("Response before fine-tuning:")
    print(respond(model, val_data[0], tokenizer, device, max_new_tokens=35))

    section("7.6 Fine-tuning")
    torch.manual_seed(123)
    with torch.no_grad():
        print("Initial training loss:", calc_loss_loader(train_loader, model, device, num_batches=5))
        print("Initial validation loss:", calc_loss_loader(val_loader, model, device, num_batches=5))

    start_time = time.time()
    torch.manual_seed(123)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.00005, weight_decay=0.1)
    num_epochs = 2
    train_losses, val_losses, tokens_seen = train_model_simple(
        model, train_loader, val_loader, optimizer, device,
        num_epochs=num_epochs, eval_freq=5, eval_iter=5,
        start_context=format_input(val_data[0]), tokenizer=tokenizer
    )
    print(f"Training completed in {(time.time() - start_time) / 60:.2f} minutes.")
    if device.type == "cuda":
        print(f"Peak GPU memory: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GiB")

    epochs_tensor = torch.linspace(0, num_epochs, len(train_losses))
    plot_losses(epochs_tensor, tokens_seen, train_losses, val_losses)

    section("7.7 Saving model and test responses")
    file_name = f"{re.sub(r'[ ()]', '', CHOOSE_MODEL)}-sft.pth"
    torch.save(model.state_dict(), file_name)
    print(f"Model saved as {file_name}")

    model.eval()
    for entry in tqdm(test_data):
        entry["model_response"] = respond(model, entry, tokenizer, device)
    with open("instruction-data-with-response.json", "w", encoding="utf-8") as file:
        json.dump(test_data, file, indent=4)

    for entry in test_data[:3]:
        print(format_input(entry))
        print(f"\nCorrect response:\n>> {entry['output']}")
        print(f"\nModel response:\n>> {entry['model_response']}")
        print("-------------------------------------")


if __name__ == "__main__":
    main()
