"""Data-loading helpers: device prefetchers, memory-mapped and sharded
datasets, and a DataLoader factory."""

from __future__ import annotations

import os
import queue
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from torch.utils.data import DataLoader, Dataset, IterableDataset

if TYPE_CHECKING:
    from collections.abc import Callable


@dataclass
class DataLoaderConfig:
    """Configuration for high-performance data loading.

    Attributes:
        batch_size: Batch size
        num_workers: Number of data loading workers
        pin_memory: Pin memory for faster GPU transfer
        prefetch_factor: Batches to prefetch per worker
        persistent_workers: Keep workers alive between epochs
        drop_last: Drop incomplete last batch (important for DDP)
        shuffle: Shuffle data
    """

    batch_size: int = 32
    num_workers: int | None = None  # Auto-detect
    pin_memory: bool | None = None  # Auto-detect
    prefetch_factor: int = 2
    persistent_workers: bool = True
    drop_last: bool = True
    shuffle: bool = True

    def __post_init__(self) -> None:
        # Auto-detect optimal settings
        if self.num_workers is None:
            cpu_count = os.cpu_count() or 4
            self.num_workers = min(cpu_count // 2, 8)

        if self.pin_memory is None:
            self.pin_memory = torch.cuda.is_available()


def _to_device(batch: Any, device: torch.device) -> Any:
    """Recursively move tensors in ``batch`` to ``device`` (non-blocking)."""
    if isinstance(batch, torch.Tensor):
        return batch.to(device, non_blocking=True)
    if isinstance(batch, dict):
        return {k: _to_device(v, device) for k, v in batch.items()}
    if isinstance(batch, (list, tuple)):
        return type(batch)(_to_device(x, device) for x in batch)
    return batch


def _record_stream(batch: Any, stream: torch.cuda.Stream) -> None:
    """Mark tensors as used on ``stream`` so the allocator does not recycle them early."""
    if isinstance(batch, torch.Tensor):
        if batch.is_cuda:
            batch.record_stream(stream)
    elif isinstance(batch, dict):
        for v in batch.values():
            _record_stream(v, stream)
    elif isinstance(batch, (list, tuple)):
        for v in batch:
            _record_stream(v, stream)


_END = object()


class AsyncPrefetcher:
    """Moves batches to ``device`` in a background thread.

    Each ``iter()`` starts a fresh producer thread and queue, so stopping
    early and re-iterating does not replay stale batches. Exceptions raised
    while loading are re-raised in the consuming thread.

    Usage:
        for batch in AsyncPrefetcher(loader, device="cuda"):
            loss = model(batch)
    """

    def __init__(
        self,
        loader: DataLoader,
        device: torch.device | str = "cuda",
        queue_size: int = 2,
    ):
        """
        Args:
            loader: Base DataLoader
            device: Target device for batches
            queue_size: Number of batches to prefetch
        """
        self.loader = loader
        self.device = torch.device(device)
        self.queue_size = queue_size

    def _produce(self, out: queue.Queue[Any], stop: threading.Event) -> None:
        def put(item: Any) -> bool:
            while not stop.is_set():
                try:
                    out.put(item, timeout=0.1)
                    return True
                except queue.Full:
                    continue
            return False

        stream = torch.cuda.Stream(self.device) if self.device.type == "cuda" else None
        try:
            for batch in self.loader:
                if stream is not None:
                    with torch.cuda.stream(stream):
                        batch = _to_device(batch, self.device)
                    stream.synchronize()
                else:
                    batch = _to_device(batch, self.device)
                if not put(batch):
                    return
        except BaseException as exc:  # surfaced to the consumer
            put(exc)
            return
        put(_END)

    def __iter__(self) -> Iterator[Any]:
        out: queue.Queue[Any] = queue.Queue(maxsize=self.queue_size)
        stop = threading.Event()
        thread = threading.Thread(target=self._produce, args=(out, stop), daemon=True)
        thread.start()
        try:
            while True:
                item = out.get()
                if item is _END:
                    return
                if isinstance(item, BaseException):
                    raise item
                yield item
        finally:
            stop.set()
            thread.join(timeout=5)

    def __len__(self) -> int:
        return len(self.loader)


class CUDAPrefetcher:
    """Overlaps host-to-device copies with compute using a side CUDA stream.

    On non-CUDA devices batches are moved synchronously.
    """

    def __init__(
        self,
        loader: DataLoader,
        device: torch.device | str = "cuda",
    ):
        self.loader = loader
        self.device = torch.device(device)
        self._stream = torch.cuda.Stream(self.device) if self.device.type == "cuda" else None

    def _load(self, batch: Any) -> Any:
        if self._stream is None:
            return _to_device(batch, self.device)
        with torch.cuda.stream(self._stream):
            return _to_device(batch, self.device)

    def __iter__(self) -> Iterator[Any]:
        loader_iter = iter(self.loader)
        try:
            next_batch = self._load(next(loader_iter))
        except StopIteration:
            return

        while True:
            batch = next_batch
            if self._stream is not None:
                current = torch.cuda.current_stream(self.device)
                current.wait_stream(self._stream)
                _record_stream(batch, current)
            try:
                next_batch = self._load(next(loader_iter))
            except StopIteration:
                yield batch
                return
            yield batch

    def __len__(self) -> int:
        return len(self.loader)


class MemoryMappedDataset(Dataset):
    """Dataset backed by memory-mapped numpy array for large datasets.

    Avoids loading entire dataset into RAM, enabling training on
    datasets larger than available memory.
    """

    def __init__(
        self,
        path: str,
        dtype: torch.dtype = torch.long,
        transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ):
        """Initialize memory-mapped dataset.

        Args:
            path: Path to .npy file (created with np.save)
            dtype: Torch dtype for output tensors
            transform: Optional transform to apply
        """
        import numpy as np

        # Memory-map the file
        self.data = np.load(path, mmap_mode="r")
        self.dtype = dtype
        self.transform = transform

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> torch.Tensor:
        # Load single item (fast due to mmap)
        item = torch.from_numpy(self.data[idx].copy()).to(self.dtype)

        if self.transform is not None:
            item = self.transform(item)

        return item


class ShardedIterableDataset(IterableDataset):
    """Streams samples from files, sharding *files* across ranks and DataLoader workers.

    Each (rank, worker) reads ``file_paths[i::world_size * num_workers]``, so no
    file is read twice. Ranks can receive different numbers of samples when
    files differ in size; DDP users must handle the resulting uneven epochs.
    """

    def __init__(
        self,
        file_paths: list[str],
        load_fn: Callable[[str], Iterator[torch.Tensor]],
        shuffle_files: bool = True,
        world_size: int | None = None,
        rank: int | None = None,
    ):
        """Initialize sharded iterable dataset.

        Args:
            file_paths: List of data file paths
            load_fn: Function to load and yield samples from a file
            shuffle_files: Shuffle the order of this worker's files each epoch
            world_size: Total number of distributed processes (auto-detect if None)
            rank: Rank of current process (auto-detect if None)
        """
        self.file_paths = file_paths
        self.load_fn = load_fn
        self.shuffle_files = shuffle_files

        # Auto-detect distributed settings
        if world_size is None:
            world_size = int(os.environ.get("WORLD_SIZE", 1))
        if rank is None:
            rank = int(os.environ.get("RANK", 0))

        self.world_size = world_size
        self.rank = rank

    def __iter__(self) -> Iterator[torch.Tensor]:
        # Shard files across workers
        worker_info = torch.utils.data.get_worker_info()

        if worker_info is not None:
            # Multi-worker: shard by worker
            num_workers = worker_info.num_workers
            worker_id = worker_info.id

            # Combine DDP rank and worker ID for sharding
            global_worker_id = self.rank * num_workers + worker_id
            total_workers = self.world_size * num_workers
        else:
            # Single worker: just use DDP rank
            global_worker_id = self.rank
            total_workers = self.world_size

        # Get files for this worker
        files = self.file_paths[global_worker_id::total_workers]

        if self.shuffle_files:
            import random

            files = files.copy()
            random.shuffle(files)

        for file_path in files:
            yield from self.load_fn(file_path)


def create_optimized_dataloader(
    dataset: Dataset,
    config: DataLoaderConfig | None = None,
    distributed: bool = False,
    prefetch: bool = True,
    device: torch.device | str | None = None,
) -> DataLoader | AsyncPrefetcher | CUDAPrefetcher:
    """Create a DataLoader (wrapped in a ``CUDAPrefetcher`` for CUDA devices).

    With ``distributed=True`` the loader uses a ``DistributedSampler``; call
    ``loader.sampler.set_epoch(epoch)`` (``prefetcher.loader.sampler`` when
    wrapped) every epoch, otherwise each epoch reuses the same shuffle.

    Args:
        dataset: PyTorch Dataset
        config: DataLoader configuration (uses defaults if None)
        distributed: Whether to use DistributedSampler
        prefetch: Whether to wrap with async prefetcher
        device: Target device for prefetching

    Returns:
        DataLoader or prefetcher wrapper
    """
    if config is None:
        config = DataLoaderConfig()

    # Create sampler for distributed training
    sampler = None
    shuffle = config.shuffle

    if distributed:
        from torch.utils.data.distributed import DistributedSampler

        sampler = DistributedSampler(dataset, shuffle=config.shuffle)
        shuffle = False  # Sampler handles shuffling

    # Create base DataLoader
    loader_kwargs: dict[str, Any] = {
        "batch_size": config.batch_size,
        "shuffle": shuffle,
        "num_workers": config.num_workers,
        "pin_memory": config.pin_memory,
        "drop_last": config.drop_last,
    }

    if sampler is not None:
        loader_kwargs["sampler"] = sampler
        loader_kwargs["shuffle"] = False

    if config.num_workers is not None and config.num_workers > 0:
        loader_kwargs["prefetch_factor"] = config.prefetch_factor
        loader_kwargs["persistent_workers"] = config.persistent_workers

    loader = DataLoader(dataset, **loader_kwargs)

    # Wrap with prefetcher if requested
    if prefetch and device is not None:
        device = torch.device(device)
        if device.type == "cuda":
            return CUDAPrefetcher(loader, device)

    return loader


def collate_variable_length(
    batch: list[torch.Tensor],
    pad_value: int = 0,
    max_length: int | None = None,
) -> torch.Tensor:
    """Collate function for variable-length sequences.

    Pads sequences to the maximum length in the batch.

    Args:
        batch: List of 1D tensors
        pad_value: Value to use for padding
        max_length: Optional maximum length (truncates if exceeded)

    Returns:
        Padded batch tensor [batch_size, max_seq_len]
    """
    lengths = [len(x) for x in batch]
    target_length = max(lengths)

    if max_length is not None:
        target_length = min(target_length, max_length)

    # Create padded tensor
    padded = torch.full(
        (len(batch), target_length),
        pad_value,
        dtype=batch[0].dtype,
    )

    for i, x in enumerate(batch):
        length = min(len(x), target_length)
        padded[i, :length] = x[:length]

    return padded


__all__ = [
    "DataLoaderConfig",
    "AsyncPrefetcher",
    "CUDAPrefetcher",
    "MemoryMappedDataset",
    "ShardedIterableDataset",
    "create_optimized_dataloader",
    "collate_variable_length",
]
