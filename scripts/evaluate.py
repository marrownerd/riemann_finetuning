from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import argparse

import torch
from datasets import load_dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from riemannian_finetuning.models.forward_only import ForwardOnlyAdapter


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=128)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checkpoint = args.checkpoint
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForSequenceClassification.from_pretrained(f"{checkpoint}/model").to(device)
    tokenizer = AutoTokenizer.from_pretrained(f"{checkpoint}/model")
    adapter_state = torch.load(f"{checkpoint}/adapter.pt", map_location="cpu", weights_only=True)
    adapter = ForwardOnlyAdapter(model, rank=int(adapter_state["rank"]))
    adapter.load_state_dict(adapter_state)

    dataset = load_dataset("nyu-mll/glue", "sst2", split=args.split)
    correct = 0
    total = 0
    model.eval()
    with torch.no_grad():
        for start in range(0, len(dataset), args.batch_size):
            rows = [dataset[index] for index in range(start, min(start + args.batch_size, len(dataset)))]
            encoded = tokenizer(
                [row["sentence"] for row in rows],
                padding=True,
                truncation=True,
                max_length=args.max_length,
                return_tensors="pt",
            )
            batch = {name: tensor.to(device) for name, tensor in encoded.items()}
            labels = torch.tensor([row["label"] for row in rows], device=device)
            predictions = model(**batch).logits.argmax(dim=-1)
            correct += int((predictions == labels).sum().item())
            total += labels.numel()
    print(f"accuracy={correct / total:.4f} ({correct}/{total})")


if __name__ == "__main__":
    main()
