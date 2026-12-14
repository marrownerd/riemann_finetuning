from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import argparse
import random

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from riemannian_finetuning.models.forward_only import ForwardOnlyAdapter
from riemannian_finetuning.optimizers.zo_rgd import ZORGD, ZORGDS


TRAIN_PAIRS = [
    ("Hello, how are you?", "Hallo, wie geht es dir?"),
    ("Good morning.", "Guten Morgen."),
    ("This is a small translation demo.", "Dies ist eine kleine Übersetzungsdemo."),
    ("The weather is nice today.", "Das Wetter ist heute schön."),
    ("I am learning machine learning.", "Ich lerne maschinelles Lernen."),
    ("The student presents the project.", "Der Student präsentiert das Projekt."),
    ("We optimize a fixed-rank model.", "Wir optimieren ein Modell mit festem Rang."),
    ("This method only uses forward passes.", "Diese Methode verwendet nur Vorwärtsdurchläufe."),
    ("Thank you for your attention.", "Danke für Ihre Aufmerksamkeit."),
    ("The experiment is running.", "Das Experiment läuft."),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Helsinki-NLP/opus-mt-en-de")
    parser.add_argument("--method", choices=("zo-rgd", "zo-rgd-s"), default="zo-rgd-s")
    parser.add_argument("--rank", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-6)
    parser.add_argument("--epsilon", type=float, default=1e-3)
    parser.add_argument("--beta", type=float, default=0.9)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="experiments/run")
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_batch(tokenizer, pairs: list[tuple[str, str]], max_length: int, device: torch.device) -> dict[str, torch.Tensor]:
    sources = [source for source, _ in pairs]
    targets = [target for _, target in pairs]
    encoded = tokenizer(
        sources,
        text_target=targets,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    return {name: tensor.to(device) for name, tensor in encoded.items()}


def loss_fn(model: torch.nn.Module, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    return model(**batch).loss


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model).to(device)
    model.eval()

    adapter = ForwardOnlyAdapter(model, rank=args.rank)
    optimizer = ZORGDS(adapter, args.learning_rate, args.epsilon, args.beta) if args.method == "zo-rgd-s" else ZORGD(adapter, args.learning_rate, args.epsilon)

    for step in range(args.steps):
        pairs = [random.choice(TRAIN_PAIRS) for _ in range(args.batch_size)]
        batch = make_batch(tokenizer, pairs, args.max_length, device)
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
