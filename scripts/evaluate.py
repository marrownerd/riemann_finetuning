from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import argparse

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from riemannian_finetuning.models.forward_only import ForwardOnlyAdapter


DEMO_TEXTS = [
    "Hello, how are you?",
    "This project demonstrates Riemannian optimization.",
    "Thank you for your attention.",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--text", action="append", help="English text to translate; repeat this option for several sentences")
    parser.add_argument("--max-length", type=int, default=64)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checkpoint = args.checkpoint
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = AutoModelForSeq2SeqLM.from_pretrained(f"{checkpoint}/model").to(device)
    tokenizer = AutoTokenizer.from_pretrained(f"{checkpoint}/model")
    adapter_state = torch.load(f"{checkpoint}/adapter.pt", map_location="cpu", weights_only=True)
    adapter = ForwardOnlyAdapter(model, rank=int(adapter_state["rank"]))
    adapter.load_state_dict(adapter_state)

    texts = args.text if args.text else DEMO_TEXTS
    model.eval()
    encoded = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=args.max_length,
        return_tensors="pt",
    ).to(device)

    with torch.no_grad():
        generated = model.generate(**encoded, max_new_tokens=args.max_length)

    translations = tokenizer.batch_decode(generated, skip_special_tokens=True)
    for source, translation in zip(texts, translations):
        print(f"EN: {source}")
        print(f"DE: {translation}")


if __name__ == "__main__":
    main()
