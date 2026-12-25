import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import tiktoken
import torch

from chapter04 import GPTModel
from finetune import BASE_CONFIG, respond


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = tiktoken.get_encoding("gpt2")
    model = GPTModel(BASE_CONFIG)
    model.load_state_dict(torch.load("gpt2-medium355M-sft.pth", map_location="cpu"))
    model.eval().to(device)
    print(f"Model loaded on {device}. Leave the instruction empty to quit.")

    while True:
        try:
            instruction = input("\nInstruction: ").strip()
            if not instruction:
                break
            input_text = input("Input (optional, Enter to skip): ").strip()
        except EOFError:
            break
        entry = {"instruction": instruction, "input": input_text}
        print("\nResponse:", respond(model, entry, tokenizer, device))


if __name__ == "__main__":
    main()
