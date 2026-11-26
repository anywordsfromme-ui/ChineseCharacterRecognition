import time
import gc

import torch
from torch.utils.data import DataLoader

from src.data.gnt_dataset import GNTDataset


INDEX = "datasets/processed/train_index.npz"
BATCH_SIZE = 64
TEST_BATCHES = 100


def benchmark(config):
    dataset = GNTDataset(INDEX)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=config["num_workers"],
        pin_memory=config["pin_memory"],
        persistent_workers=config["num_workers"] > 0,
    )

    iterator = iter(loader)

    # Прогрев
    next(iterator)

    start = time.perf_counter()
    samples = 0

    for _ in range(TEST_BATCHES):
        try:
            images, labels = next(iterator)
        except StopIteration:
            break

        samples += len(images)

    elapsed = time.perf_counter() - start

    print(f"\nWorkers: {config['num_workers']}")
    print(f"Pin memory: {config['pin_memory']}")
    print(f"Time: {elapsed:.2f} sec")
    print(f"Speed: {samples / elapsed:.1f} images/sec")
    print(f"Batches/sec: {samples / BATCH_SIZE / elapsed:.2f}")

    del iterator, loader, dataset
    gc.collect()


def main():
    configs = [
        {"num_workers": 0, "pin_memory": False},
        {"num_workers": 2, "pin_memory": False},
        {"num_workers": 4, "pin_memory": False},
        {"num_workers": 4, "pin_memory": True},
    ]

    for config in configs:
        benchmark(config)

    print("\nBenchmark completed.")


if __name__ == "__main__":
    main()