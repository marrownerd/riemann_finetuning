from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import argparse
import random

import torch
from datasets import load_dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from riemannian_finetuning.models.forward_only import ForwardOnlyAdapter
from riemannian_finetuning.optimizers.zo_rgd import ZORGD, ZORGDS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="google/bert_uncased_L-2_H-128_A-2")
    parser.add_argument("--dataset", default="nyu-mll/glue")
    parser.add_argument("--task", default="sst2")
    parser.add_argument("--method", choices=("zo-rgd", "zo-rgd-s"), default="zo-rgd-s")
    parser.add_argument("--rank", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-6)
    parser.add_argument("--epsilon", type=float, default=1e-3)
    parser.add_argument("--beta", type=float, default=0.9)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="experiments/run")
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_batch(tokenizer, rows: list[dict], max_length: int, device: torch.device) -> dict[str, torch.Tensor]:
    encoded = tokenizer(
        [row["sentence"] for row in rows],
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    batch = {name: tensor.to(device) for name, tensor in encoded.items()}
    batch["labels"] = torch.tensor([row["label"] for row in rows], dtype=torch.long, device=device)
    return batch


def loss_fn(model: torch.nn.Module, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    return model(**batch).loss


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=2).to(device)
    model.eval()
    dataset = load_dataset(args.dataset, args.task, split="train")

    adapter = ForwardOnlyAdapter(model, rank=args.rank)
    optimizer = ZORGDS(adapter, args.learning_rate, args.epsilon, args.beta) if args.method == "zo-rgd-s" else ZORGD(adapter, args.learning_rate, args.epsilon)

    for step in range(args.steps):
        indices = torch.randint(0, len(dataset), (args.batch_size,)).tolist()
        rows = [dataset[int(index)] for index in indices]
        batch = make_batch(tokenizer, rows, args.max_length, device)
        scalar = optimizer.step(batch, loss_fn)
        if step % 10 == 0 or step == args.steps - 1:
            print(f"step={step + 1}/{args.steps} directional_scalar={scalar:.6g}")

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    torch.save(adapter.state_dict(), output / "adapter.pt")
    model.save_pretrained(output / "model")
    tokenizer.save_pretrained(output / "model")
    print(f"saved checkpoint to {output}")


if __name__ == "__main__":
    main()
