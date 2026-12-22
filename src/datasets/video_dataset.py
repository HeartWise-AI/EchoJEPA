# src/datasets/video_dataset.py
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import contextlib
import inspect
import math
import os
import pathlib
import sys
import threading
import warnings
from logging import getLogger

import io
import boto3
from botocore.config import Config

import numpy as np
import pandas as pd
import torch
import torchvision
from decord import VideoReader, cpu

from src.datasets.utils.color_order import fix_legacy_colors
from src.datasets.utils import frame_sampling
from src.datasets.utils.dataloader import ConcatIndices, MonitoredDataset, NondeterministicDataLoader
from src.datasets.utils.weighted_sampler import DistributedWeightedSampler

_GLOBAL_SEED = 0
logger = getLogger()

# Use a lock so only one thread can swap `stderr` at a time. Forks wait for the lock,
# preventing child processes from inheriting discarded `stderr`.
_stderr_swap = threading.Lock()
os.register_at_fork(before=_stderr_swap.acquire, after_in_parent=_stderr_swap.release,
                    after_in_child=_stderr_swap.release)


@contextlib.contextmanager
def _native_stderr_discarded():
    """Discard all `stderr` output inside the block, including native C++ output from `decord`.
    This prevents failed-video logs from exposing paths or file bytes. `stderr` from other
    threads during the block is discarded as well.
    """
    with _stderr_swap:
        if sys.stderr is not None:
            sys.stderr.flush()
        try:
            saved = os.dup(2)
        except OSError:     # no `stderr` to protect.
            saved = None
        if saved is None:
            yield
            return
        devnull = os.open(os.devnull, os.O_WRONLY)
        try:
            os.dup2(devnull, 2)
            yield
        # Restoration must happen even if `VideoReader` throws an exception.
        finally:
            os.dup2(saved, 2)
            os.close(saved)
            os.close(devnull)


# Short-clip temporal policies (docs/temporal_padding.md). "black" is the baseline. "cycle" plays the video in a
# loop at the same frame step (`cyclic_clip_indices`); "loop" repeats the clip's own real frames
# (`loop_clip_indices`).
TEMPORAL_PADDING_POLICIES = ("black", "loop", "cycle")


def validate_temporal_padding(policy):
    """Return `policy` if it names a temporal-padding policy, else raise. Strict on purpose: a typo
    or `null` in a config must not silently fall back to another policy."""
    if not isinstance(policy, str) or policy not in TEMPORAL_PADDING_POLICIES:
        raise ValueError(f"temporal_padding must be one of {TEMPORAL_PADDING_POLICIES}, got {policy!r}.")
    return policy


def cyclic_clip_indices(num_frames, frames_per_clip, step, start=0):
    """Frame indices of a clip read from a video played in a loop: position `k` takes frame
    `(start + k * step) mod num_frames`, rounded to the nearest frame (halves up), so the clip keeps the same frame
    step across the wrap from the last frame back to the first. `step` may be fractional (at least 1 is expected,
    but any positive step works); `start` is the phase (0 <= start < num_frames)."""
    if num_frames < 1:
        raise ValueError("A video needs at least one frame.")
    if step <= 0:
        raise ValueError(f"The frame step must be positive, got {step}.")
    offsets = np.floor(start + np.arange(frames_per_clip) * float(step) + 0.5).astype(np.int64)
    return offsets % num_frames


def loop_clip_indices(indices, n_real):
    """The looped clip: position `j` takes the source frame of position `j % n_real`, so the clip's
    real frames repeat from its start, in their original order, until every position is filled.

    `indices[:n_real]` must be the clip's real (strictly increasing) source indices; later entries
    are ignored. The repeated unit holds no index twice, so no frame is shown twice in a row unless
    `n_real == 1`.
    """
    indices = np.asarray(indices)
    if not 1 <= n_real <= len(indices):
        raise ValueError(f"n_real must be in [1, {len(indices)}], got {n_real}.")
    return indices[np.arange(len(indices)) % n_real]


def recycled_frame_mask(clip_indices):
    """(B, T) bool: True where a real frame (index >= 0) repeats a source index seen earlier in the
    same clip. Its first occurrence is not recycled; black padding (`-1`) never is."""
    idx = _as_clip_index_array(clip_indices)
    t = idx.shape[1]
    earlier = np.tril(np.ones((t, t), dtype=bool), k=-1)  # earlier[j, k]: position k comes before j
    seen = ((idx[:, :, None] == idx[:, None, :]) & earlier).any(axis=2)
    return (idx >= 0) & seen


def clip_index_stats(clip_indices):
    """Per-clip diagnostics of the loader's `clip_indices` ((B, T) or (T,), numpy or CPU tensor),
    from the indices alone. Every position is exactly one of: a unique source frame (first
    occurrence of its index), a recycled frame (a repeat of an earlier index; loop policy), or black
    padding (`-1`), so the three fractions sum to 1.

    Returns a dict of (B,) float64 arrays:
        unique_frame_frac: distinct source frames / T.
        recycled_frame_frac: recycled positions / T.
        padded_frame_frac: black padding positions / T.
        loop_junctions: wraparound junctions, i.e. real indices smaller than the previous real
            index. A static clip of one repeated frame has none.
    """
    idx = _as_clip_index_array(clip_indices)
    b, t = idx.shape
    real = idx >= 0
    recycled = recycled_frame_mask(idx)
    # Value of the most recent real index before each position (padding in between is skipped).
    real_pos = np.where(real, np.arange(t), -1)
    prev_pos = np.concatenate([np.full((b, 1), -1), np.maximum.accumulate(real_pos, axis=1)[:, :-1]], axis=1)
    prev_val = np.take_along_axis(idx, np.maximum(prev_pos, 0), axis=1)
    junctions = real & (prev_pos >= 0) & (idx < prev_val)
    return {
        "unique_frame_frac": (real & ~recycled).sum(axis=1) / float(t),
        "recycled_frame_frac": recycled.sum(axis=1) / float(t),
        "padded_frame_frac": (~real).sum(axis=1) / float(t),
        "loop_junctions": junctions.sum(axis=1).astype(np.float64),
    }


def _as_clip_index_array(clip_indices):
    idx = np.asarray(clip_indices)
    if idx.ndim == 1:
        idx = idx[None]
    if idx.ndim != 2 or idx.shape[1] == 0:
        raise ValueError(f"clip_indices must be (B, T) or (T,) with T > 0, got shape {idx.shape}.")
    if not np.issubdtype(idx.dtype, np.integer):
        raise ValueError(f"clip_indices must be integers, got {idx.dtype}.")
    if (idx < -1).any():
        raise ValueError("clip_indices hold source frame indices (>= 0) or -1 for black padding only.")
    return idx


# How many replacement samples one `__getitem__` call may draw after the requested sample fails to
# load before it raises instead of retrying forever. Loads fail rarely, so a long run of failures is
# very unlikely by chance; 11 in a row (the sample and 10 replacements) means the storage or the manifest
# is broken, and drawing more would only hide that.
DEFAULT_MAX_REPLACEMENTS = 10

# Seconds a DataLoader with worker processes waits for a batch before raising
# `RuntimeError("DataLoader timed out ...")`; 0 waits forever (PyTorch's default). The 2.1 trainer
# (`data.loader_timeout`) and the frozen probes (top-level `loader_timeout`) default to it. The wait
# restarts whenever any worker delivers a batch, so it fires only when no batch at all arrives for this
# long. In pretraining a batch normally arrives every few seconds, and one slow NAS read delays a single
# worker by seconds to minutes; 15 minutes of silence means workers are hung (I/O that never returns,
# a stuck decoder), not slow. The trainer's retry guard waits again after a timeout, so a stall shorter
# than ~6 timeouts still recovers.
# It is half the 30-minute NCCL timeout (src/utils/distributed.py): when one rank's loader stalls, that
# rank logs the timeout before the other ranks, waiting for it in a collective, abort.
DEFAULT_LOADER_TIMEOUT = 900


def validate_max_replacements(max_replacements):
    """Return `max_replacements` if it is an integer >= 0, else raise."""
    if isinstance(max_replacements, bool) or not isinstance(max_replacements, (int, np.integer)) \
            or max_replacements < 0:
        raise ValueError(f"max_replacements must be an integer >= 0, got {max_replacements!r}.")
    return int(max_replacements)


def dataloader_timeout(timeout, num_workers):
    """The `timeout` to give a `DataLoader` with `num_workers` workers: `timeout` seconds (validated:
    a finite number >= 0, where 0 disables it), or 0 without workers, since PyTorch times out only
    worker processes and refuses a timeout for loading in the main process."""
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) \
            or timeout < 0:
        raise ValueError(f"loader_timeout must be a number of seconds >= 0 (0 disables it), got {timeout!r}.")
    if num_workers == 0:
        if timeout > 0:
            logger.info("loader_timeout ignored: without worker processes, loading cannot be timed out.")
        return 0
    return timeout


def _worker_init_fn(_):
    # keep each worker to 1 CPU thread to avoid oversubscription
    try:
        import torch as _torch, cv2, os as _os
        _torch.set_num_threads(1)
        try:
            cv2.setNumThreads(1)
        except Exception:
            pass
        _os.environ["OMP_NUM_THREADS"] = "1"
        _os.environ["MKL_NUM_THREADS"] = "1"
    except Exception:
        pass


def make_videodataset(
    data_paths,
    batch_size,
    frames_per_clip=8,
    dataset_fpcs=None,
    frame_step=4,
    duration=None,
    fps=None,
    num_clips=1,
    random_clip_sampling=True,
    allow_clip_overlap=False,
    filter_short_videos=False,
    filter_long_videos=int(10**9),
    transform=None,
    shared_transform=None,
    rank=0,
    world_size=1,
    datasets_weights=None,
    collator=None,
    drop_last=True,
    num_workers=10,
    pin_mem=True,
    persistent_workers=True,
    deterministic=True,
    log_dir=None,
    in_order=True,
    fractional_frame_step=False,
    temporal_padding="black",
    loader_timeout=0,
    conditioning_labels=None,
):
    # Validated before the dataset reads its manifests, so a bad value fails fast.
    timeout = dataloader_timeout(loader_timeout, num_workers)
    dataset = VideoDataset(
        data_paths=data_paths,
        datasets_weights=datasets_weights,
        frames_per_clip=frames_per_clip,
        dataset_fpcs=dataset_fpcs,
        duration=duration,
        fps=fps,
        frame_step=frame_step,
        num_clips=num_clips,
        random_clip_sampling=random_clip_sampling,
        allow_clip_overlap=allow_clip_overlap,
        filter_short_videos=filter_short_videos,
        filter_long_videos=filter_long_videos,
        shared_transform=shared_transform,
        transform=transform,
        fractional_frame_step=fractional_frame_step,
        temporal_padding=temporal_padding,
        conditioning_labels=conditioning_labels,
    )

    log_dir = pathlib.Path(log_dir) if log_dir else None
    if log_dir:
        log_dir.mkdir(parents=True, exist_ok=True)
        # Worker ID will replace '%w'
        resource_log_filename = log_dir / f"resource_file_{rank}_%w.csv"
        dataset = MonitoredDataset(
            dataset=dataset,
            log_filename=str(resource_log_filename),
            log_interval=10.0,
            monitor_interval=5.0,
        )

    logger.info("VideoDataset dataset created")
    if datasets_weights is not None:
        dist_sampler = DistributedWeightedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True)
    else:
        dist_sampler = torch.utils.data.distributed.DistributedSampler(
            dataset, num_replicas=world_size, rank=rank, shuffle=True
        )

    dl_kwargs = dict(
        dataset=dataset,
        collate_fn=collator,
        sampler=dist_sampler,
        batch_size=batch_size,
        drop_last=drop_last,
        pin_memory=pin_mem,
        num_workers=num_workers,
        persistent_workers=(num_workers > 0) and persistent_workers,
        worker_init_fn=_worker_init_fn,
        timeout=timeout,
    )
    if num_workers > 0:
        dl_kwargs["prefetch_factor"] = 1  # safe default; change as needed
        # Set `in_order=False` to allow workers to yield batches as soon as they are ready, avoiding
        # stalls from slow storage. Keep ordered loading for evaluation/inference when output order
        # must match the input CSV.
        # Older PyTorch releases (requirements allow any torch>=2) have no `in_order`, so it is
        # passed only when unordered loading is requested and the installed version supports it.
        if not in_order:
            if "in_order" in inspect.signature(torch.utils.data.DataLoader).parameters:
                dl_kwargs["in_order"] = False
            else:
                logger.warning("`in_order=False` ignored: this PyTorch DataLoader has no `in_order`, "
                               "so batches are delivered in order.")

    if deterministic:
        data_loader = torch.utils.data.DataLoader(**dl_kwargs)
    else:
        # custom loader variant with relaxed determinism
        data_loader = NondeterministicDataLoader(**dl_kwargs)

    logger.info("VideoDataset unsupervised data loader created")
    return dataset, data_loader, dist_sampler


class VideoDataset(torch.utils.data.Dataset):
    """
    Video classification dataset that supports both local filesystem and S3 paths.

    Every clip has exactly `frames_per_clip` frames. A video that is too short for a whole clip is
    sampled in full, chronologically from its first frame, giving `n_real < frames_per_clip` real
    frames; `temporal_padding` decides how the remaining positions are filled
    (docs/temporal_padding.md):

    - "black" (default, the baseline): black frames reported at clip index `-1`; padding frames
      never duplicate real video frames.
    - "loop": position `j >= n_real` repeats real frame `j % n_real`, i.e. the clip's own real
      frames again from its start, chronological within each repetition, with their true source
      indices. The sampled indices, `n_real` and the random window of long videos are exactly those
      of "black"; a video long enough for a whole clip is sampled identically by both policies.
    - "cycle": the video (or its segment, with `num_clips > 1`) is played in a loop (wrap, not
      ping-pong) and read at the same frame step throughout (`cyclic_clip_indices`), so the step
      across the wrap equals every other step. Training (`random_clip_sampling`) starts at a random
      phase of the loop; evaluation at the first frame. Every position is a real frame with its
      true index (no `-1`), so every tubelet is a loss target. A clip that "black" fills without
      padding is identical under all three policies, including its random window. Wrap rather than
      ping-pong: an echo loop of one cardiac cycle is cyclic, so after its last frame comes,
      physiologically, its first; playing it backwards would show the heart moving in reverse. A
      clip that is not a whole number of cycles shows a phase jump at each wrap. With
      `fractional_frame_step` the loop is read at the fractional step, by the same rule.

    A sample that cannot be loaded is replaced, in `__getitem__`, by a random other sample, as
    upstream does; after `max_replacements` replacements that all fail too, `__getitem__` raises
    `RuntimeError` instead of retrying forever.

    `fractional_frame_step=True` samples at the exact rate asked for (`fps` or `duration`)
    instead of a whole frame step (src/datasets/utils/frame_sampling.py); every padding policy
    applies to its short clips. Off by default, so that runs made before it read the same frames.

    `conditioning_labels` (the labels table of `model.predictor_conditioning`,
    src/datasets/utils/clip_conditioning.py): the sample's label (the manifest's second field otherwise)
    becomes its int64 [view id, acquisition id, kind id], for video and image rows alike, so the mask collator
    batches the ids with their clips. Off (None) by default.
    """

    def __init__(
        self,
        data_paths,
        datasets_weights=None,
        frames_per_clip=16,
        fps=None,
        dataset_fpcs=None,
        frame_step=4,
        num_clips=1,
        transform=None,
        shared_transform=None,
        random_clip_sampling=True,
        allow_clip_overlap=False,
        filter_short_videos=False,
        filter_long_videos=int(10**9),
        duration=None,  # duration in seconds
        fractional_frame_step=False,
        temporal_padding="black",
        max_replacements=DEFAULT_MAX_REPLACEMENTS,
        conditioning_labels=None,
    ):
        if isinstance(data_paths, str):
            data_paths = [data_paths]
        self.temporal_padding = validate_temporal_padding(temporal_padding)
        self.max_replacements = validate_max_replacements(max_replacements)
        self.data_paths = data_paths
        self.datasets_weights = datasets_weights
        self.frame_step = frame_step
        self.num_clips = num_clips
        self.transform = transform
        self.shared_transform = shared_transform
        self.random_clip_sampling = random_clip_sampling
        self.allow_clip_overlap = allow_clip_overlap
        self.filter_short_videos = filter_short_videos
        self.filter_long_videos = filter_long_videos
        self.duration = duration
        self.fps = fps
        self.fractional_frame_step = bool(fractional_frame_step)

        # Initialize S3 client lazily per worker (avoid pickling/FD sharing)
        self.s3_client = None

        if sum([v is not None for v in (fps, duration, frame_step)]) != 1:
            raise ValueError(f"Must specify exactly one of either {fps=}, {duration=}, or {frame_step=}.")

        if dataset_fpcs is None:
            self.dataset_fpcs = [frames_per_clip for _ in data_paths]
        else:
            if len(dataset_fpcs) != len(data_paths):
                raise ValueError("Frames per clip not properly specified for data paths")
            self.dataset_fpcs = dataset_fpcs

        if VideoReader is None:
            raise ImportError('Unable to import "decord" which is required to read videos.')

        # Load video paths and labels from the annotation file(s)
        samples, labels = [], []
        self.num_samples_per_dataset = []
        for data_path in self.data_paths:
            if data_path.endswith(".csv"):
                try:
                    data = pd.read_csv(data_path, header=None, delimiter=" ")
                except pd.errors.ParserError:
                    data = pd.read_csv(data_path, header=None, delimiter="::")
                samples.extend(list(data.values[:, 0]))
                labels.extend(list(data.values[:, 1]))
                self.num_samples_per_dataset.append(len(data))
            elif data_path.endswith(".npy"):
                data = np.load(data_path, allow_pickle=True)
                data = [repr(x)[1:-1] for x in data]
                samples.extend(data)
                labels.extend([0] * len(data))
                self.num_samples_per_dataset.append(len(data))

        self.per_dataset_indices = ConcatIndices(self.num_samples_per_dataset)

        self.sample_weights = None
        if self.datasets_weights is not None:
            self.sample_weights = []
            for dw, ns in zip(self.datasets_weights, self.num_samples_per_dataset):
                self.sample_weights.extend([dw / ns] * ns)

        self.samples = samples
        self.labels = labels

        # Per-row (view, acquisition) ids of the predictor conditioning (int16 [N, 2]; None without it).
        self.conditioning_ids, self.conditioning_summary = None, None
        if conditioning_labels is not None:
            from src.datasets.utils.clip_conditioning import label_samples

            self.conditioning_ids, self.conditioning_summary = label_samples(
                samples, self.num_samples_per_dataset, conditioning_labels)

        # Log counts only; never include manifest paths, since they may identify patients.
        logger.info(f"Loaded {len(self.samples)} samples")

    def _label_of(self, index):
        """The manifest label of a row, or its [view id, acquisition id, kind id] (int64) with `conditioning_labels`."""
        if self.conditioning_ids is not None:
            return self.conditioning_ids[index].astype(np.int64)
        return self.labels[index]

    def describe(self, index):
        """Safe replacement for printing the filename to avoid exposing sensitive information:
        Identify a sample by its manifest index in `data_paths` and line number (not the manifest's
        name), without its path.
        """
        dataset_idx, row = self.per_dataset_indices[index]
        return f"sample {index} (manifest {dataset_idx}, line {row + 1})"

    # ---------- S3 helper ----------
    def _ensure_s3_client(self):
        if self.s3_client is None:
            self.s3_client = boto3.client(
                "s3",
                config=Config(
                    max_pool_connections=32,
                    retries={"max_attempts": 5, "mode": "standard"},
                ),
            )

    # ---------- Dataset API ----------
    def __getitem__(self, index):
        # Keep trying new indices until a valid sample is loaded (matches default behavior), but at
        # most `max_replacements` times: raising lets the trainer's retry guard, then the process,
        # fail instead of a worker spinning forever. Below the bound, the draws are upstream's.
        requested, replacements = index, 0
        while True:
            sample_path = self.samples[index]
            if isinstance(sample_path, str):
                is_image = sample_path.split(".")[-1].lower() in ("jpg", "jpeg", "png")
                loaded = self.get_item_image(index) if is_image else self.get_item_video(index)
                if loaded:
                    return loaded
            if replacements == self.max_replacements:
                tried = self.describe(requested)
                if replacements:
                    tried += f" and its {replacements} random replacements (the last: {self.describe(index)})"
                raise RuntimeError(f"Failed to load {tried}; max_replacements={self.max_replacements} reached, so "
                                   "the videos are probably unreachable or the manifest is wrong.")
            replacements += 1
            warnings.warn(f"Retrying with new sample, failed to load {self.describe(index)}.")
            index = np.random.randint(len(self))

    def get_item_video(self, index):
        sample_uri = self.samples[index]
        dataset_idx, _ = self.per_dataset_indices[index]
        frames_per_clip = self.dataset_fpcs[dataset_idx]

        buffer, clip_indices = self.loadvideo_decord(sample_uri, frames_per_clip)
        if buffer is None or len(buffer) == 0:
            return None

        label = self._label_of(index)

        def split_into_clips(video):
            fpc = frames_per_clip
            nc = self.num_clips
            return [video[i * fpc : (i + 1) * fpc] for i in range(nc)]

        if self.shared_transform is not None:
            buffer = self.shared_transform(buffer)
        buffer = split_into_clips(buffer)
        if self.transform is not None:
            buffer = [self.transform(clip) for clip in buffer]

        return buffer, label, clip_indices

    def get_item_image(self, index):
        sample_uri = self.samples[index]
        dataset_idx, _ = self.per_dataset_indices[index]
        fpc = self.dataset_fpcs[dataset_idx]

        try:
            if isinstance(sample_uri, str) and sample_uri.startswith("s3://"):
                # S3 image
                self._ensure_s3_client()
                bucket_name, key = sample_uri.replace("s3://", "").split("/", 1)
                response = self.s3_client.get_object(Bucket=bucket_name, Key=key)
                image_bytes = response["Body"].read()
                image_tensor = torchvision.io.decode_image(
                    torch.from_numpy(np.frombuffer(image_bytes, np.uint8)),
                    mode=torchvision.io.ImageReadMode.RGB,
                )
            else:
                # Local image
                image_tensor = torchvision.io.read_image(path=sample_uri, mode=torchvision.io.ImageReadMode.RGB)
        except Exception as e:
            logger.warning(f"Failed to load image {self.describe(index)}: {type(e).__name__}.")
            return None

        label = self._label_of(index)
        # A still is a static clip: every position shows source frame 0, a real frame (never `-1` padding), so
        # every tubelet is a loss target. int64 like the video clips' indices, so that a batch mixing stills and
        # videos collates.
        clip_indices = [np.zeros(fpc, dtype=np.int64)]

        frame = image_tensor.unsqueeze(dim=0).permute((0, 2, 3, 1))  # [1, H, W, 3]
        if self.shared_transform is None and self.transform is not None:
            # Transform the single frame, then repeat it to `fpc` frames. A clip transform draws its random crop
            # once per clip and applies it to every frame alike, so this equals transforming the repeated clip
            # (tests/datasets/test_stills_pretraining.py), at 1/fpc of the cost.
            return [self.transform(frame).repeat(1, fpc, 1, 1)], label, clip_indices

        # Expand to [T, H, W, 3]
        buffer = frame.repeat((fpc, 1, 1, 1))

        if self.shared_transform is not None:
            buffer = self.shared_transform(buffer)
        if self.transform is not None:
            buffer = [self.transform(buffer)]

        return buffer, label, clip_indices

    def debug_sample_loading(self, index):
        # Prints the sample's path: for interactive debugging only; training never calls it.
        sample_uri = self.samples[index]
        print(f"Attempting to load sample {index}: {sample_uri}")
        print(f"Sample type: {type(sample_uri)}")
        print(f"Is string: {isinstance(sample_uri, str)}")
        print(f"Starts with s3://: {sample_uri.startswith('s3://') if isinstance(sample_uri, str) else False}")

        if self.s3_client is None:
            print("S3 client not initialized")
            return

        try:
            bucket_name, key = sample_uri.replace("s3://", "").split("/", 1)
            print(f"Bucket: {bucket_name}, Key: {key}")
            response = self.s3_client.head_object(Bucket=bucket_name, Key=key)
            print(f"Object exists, size: {response['ContentLength']}")
        except Exception as e:
            print(f"S3 error: {e}")

    # ---------- Core video loader ----------
    def loadvideo_decord(self, sample_uri, fpc):
        """
        Unified loader:
          - Local path: matches the default filesystem logic exactly.
          - S3 path: mirrors the same semantics (size check, skip behavior, sampling math).
        Returns (buffer[T,H,W,3], clip_indices) or ([], None) on skip/failure.
        
        Note: warnings give the reason only, never the file paths. `__getitem__` identifies the
        affected sample by its manifest line number.
        """
        # --- Local filesystem branch
        if not (isinstance(sample_uri, str) and sample_uri.startswith("s3://")):
            fname = sample_uri
            # Make one try, since the file may disappear or lose permissions between calls.
            # Avoid exposing filesystem errors because their messages may include the path.
            try:
                if not os.path.exists(fname):
                    warnings.warn("Video file not found.")
                    return [], None

                _fsize = os.path.getsize(fname)
                if self.filter_long_videos and _fsize > self.filter_long_videos:
                    warnings.warn(f"Skipping long video of size _fsize={_fsize} (bytes).")
                    return [], None

                with _native_stderr_discarded():  # `decord`` streams the file from its path.
                    vr = VideoReader(fname, num_threads=-1, ctx=cpu(0))
            except Exception as e:
                logger.warning(f"Failed to load video: {type(e).__name__}.")
                return [], None

            return self._sample_and_fix(vr, fpc, sample_uri)

        # --- S3 branch
        try:
            bucket, key = sample_uri.replace("s3://", "").split("/", 1)
            self._ensure_s3_client()

            try:
                head = self.s3_client.head_object(Bucket=bucket, Key=key)
            except self.s3_client.exceptions.NoSuchKey:
                warnings.warn("Video object not found on S3.")
                return [], None
            except self.s3_client.exceptions.ClientError as e:
                # Could be NoSuchKey or perms; treat as skip like default
                logger.warning(f"S3 access error: {type(e).__name__}.")
                return [], None

            fsize = head.get("ContentLength", 0)
            if self.filter_long_videos and fsize > self.filter_long_videos:
                warnings.warn(f"Skipping long video of size _fsize={fsize} (bytes).")
                return [], None

            obj = self.s3_client.get_object(Bucket=bucket, Key=key)
            data = obj["Body"].read()
            if not data:
                logger.warning("Empty S3 object.")
                return [], None

            bio = io.BytesIO(data)
            with _native_stderr_discarded():
                vr = VideoReader(bio, num_threads=-1, ctx=cpu(0))

        except Exception as e:
            logger.warning(f"Failed to load video: {type(e).__name__}.")
            return [], None

        return self._sample_and_fix(vr, fpc, sample_uri)

    def _sample_and_fix(self, vr, fpc, sample_uri):
        """Sample clips, then undo the legacy YBR colour swap of MHI DeepEcho MP4s (src/datasets/utils/color_order.py)."""
        buffer, clip_indices = self._sample_from_vr(vr, fpc)
        return fix_legacy_colors(buffer, sample_uri, "RGB"), clip_indices

    # ---------- Sampling (shared by local & S3) ----------
    def _sample_from_vr(self, vr, fpc):
        if len(vr) == 0:
            warnings.warn("Skipping video without frames.")
            return [], None
        if self.fractional_frame_step:
            return self._sample_fractional(vr, fpc)
        fstp = self.frame_step
        if self.duration is not None or self.fps is not None:
            try:
                video_fps = float(vr.get_avg_fps())
            except Exception as e:
                logger.warning(f"FPS unavailable: {type(e).__name__}.")
                video_fps = float("nan")
            # Clamp the sampling step to at least 1: lets low-FPS or very short videos be sampled
            # frame by frame instead of failing validation.
            if not (math.isfinite(video_fps) and video_fps > 0):
                # If FPS is unavailable, fall back to a frame step of 1 (sample every frame),
                # matching the assumption used to compute the manifest’s `needs_padding` flag.
                warnings.warn(f"Unusable FPS {video_fps}: sampling every frame.")
                fstp = 1
            elif self.duration is not None:
                assert self.fps is None
                fstp = max(1, int(self.duration * math.ceil(video_fps) / fpc))
            else:
                assert self.duration is None
                fstp = max(1, int(math.ceil(video_fps) // self.fps))  # whole integer even when FPS is a float like 8.0.

        # Validate frame step, fps
        # if not hasattr(self, "_logged_mode"):
        #     mode = "fps" if self.fps is not None else ("duration" if self.duration is not None else "frame_step")
        #     logger.info(f"[Temporal mode={mode}] self.fps={self.fps} self.duration={self.duration} "
        #                 f"self.frame_step={self.frame_step} video_fps={video_fps if 'video_fps' in locals() else 'n/a'} "
        #                 f"fstp={fstp}")
        #     self._logged_mode = True

        assert fstp is not None and fstp > 0
        clip_len = int(fpc * fstp)

        if self.filter_short_videos and len(vr) < clip_len:
            warnings.warn(f"Skipping video of length {len(vr)}.")
            return [], None

        try:
            # Decord may report a corrupt stream's path to native stderr at either stage.
            with _native_stderr_discarded():
                vr.seek(0)  # Go to start of video before sampling frames
        except Exception as e:
            logger.warning(f"Failed to decode video: {type(e).__name__}.")
            return [], None

        # Partition video into equal sized segments and sample each clip
        partition_len = len(vr) // self.num_clips

        # Pad short videos to `frames_per_clip` with black frames matching the decoded shape and dtype.
        # Padding frames are marked with clip index `-1`; the last real frame is decoded, then replaced with black.
        # Under "loop", the same real frames are first chosen, then repeated in place of the padding. Under "cycle",
        # a clip that "black" would pad is read instead from its segment played in a loop (`segment_start`,
        # `segment_len`) at step `fstp`.
        all_indices, clip_indices, pad_masks = [], [], []
        for i in range(self.num_clips):
            n_real = fpc
            if partition_len > clip_len:
                # sample a random window of clip_len frames within the segment
                end_indx = clip_len
                if self.random_clip_sampling:
                    end_indx = np.random.randint(clip_len, partition_len)
                start_indx = end_indx - clip_len
                indices = np.linspace(start_indx, end_indx, num=fpc)
                indices = np.clip(indices, start_indx, end_indx - 1).astype(np.int64)
                indices = indices + i * partition_len
            else:
                if not self.allow_clip_overlap:
                    base = max(1, partition_len // fstp)    # never an all-black clip.
                    n_real = min(base, fpc)
                    indices = np.linspace(0, partition_len, num=base)
                    if base < fpc:
                        indices = np.concatenate(
                            (indices, np.ones(fpc - base) * partition_len)
                        )
                    indices = np.clip(indices, 0, partition_len - 1).astype(np.int64)
                    indices = indices + i * partition_len
                    segment_start, segment_len = i * partition_len, max(1, partition_len)
                else:
                    sample_len = min(clip_len, len(vr)) - 1
                    # Treat `sample_len` as the window's last frame index, not its length. Upstream counted
                    # frames and clipped indices as if it were the length, so even a long video got a padding
                    # frame, and the last frame never read.
                    base = max(1, (sample_len + 1) // fstp)
                    n_real = min(base, fpc)
                    indices = np.linspace(0, sample_len, num=base)
                    if base < fpc:
                        indices = np.concatenate(
                            (indices, np.ones(fpc - base) * sample_len)
                        )
                    indices = np.clip(indices, 0, sample_len).astype(np.int64)
                    clip_step = 0
                    if len(vr) > clip_len and self.num_clips > 1:
                        clip_step = (len(vr) - clip_len) // (self.num_clips - 1)
                    indices = indices + i * clip_step
                    segment_start, segment_len = i * clip_step, sample_len + 1

            if self.temporal_padding == "cycle" and n_real < fpc:
                phase = np.random.randint(segment_len) if self.random_clip_sampling else 0
                indices = segment_start + cyclic_clip_indices(segment_len, fpc, fstp, start=phase)
                n_real = fpc

            # Clamp decoded frame indices to the valid video range, which prevents `-1` from being treated as
            # the last real frame when `-1` is reserved for padding.
            indices = np.clip(indices, 0, len(vr) - 1)
            pad = np.arange(fpc) >= n_real
            if self.temporal_padding == "loop":
                # Recycled positions are decoded real frames with their true indices: nothing is padding.
                indices, pad = loop_clip_indices(indices, n_real), np.zeros(fpc, dtype=bool)
            clip_indices.append(np.where(pad, -1, indices))
            pad_masks.append(pad)
            all_indices.extend(list(indices))

        return self._decode(vr, all_indices, clip_indices, pad_masks)

    def _decode(self, vr, all_indices, clip_indices, pad_masks):
        """Decode the sampled frames and black out the padding frames."""
        try:
            with _native_stderr_discarded():
                buffer = vr.get_batch(all_indices).asnumpy()
        except Exception as e:
            logger.warning(f"Failed to decode video: {type(e).__name__}.")
            return [], None
        buffer[np.concatenate(pad_masks)] = 0
        return buffer, clip_indices

    def _sample_fractional(self, vr, fpc):
        """`_sample_from_vr` with a fractional frame step (`fractional_frame_step`): clips at the exact rate asked
        for. A video too short for a whole clip is filled as `temporal_padding` says: black frames (clip index -1),
        under "loop" the clip's own real frames again from its start, or under "cycle" read from its segment played
        in a loop at the same fractional step (`cyclic_clip_indices`, the rule of the whole-step sampler: the same
        segment, a random phase in training and frame 0 in evaluation; with a whole step its indices are those of
        the whole-step sampler's cycle)."""
        video_fps = None
        if self.duration is not None or self.fps is not None:
            try:
                video_fps = float(vr.get_avg_fps())
            except Exception as e:
                logger.warning(f"FPS unavailable: {type(e).__name__}.")
                video_fps = float("nan")
            if not (math.isfinite(video_fps) and video_fps > 0):
                warnings.warn(f"Unusable FPS {video_fps}: sampling every frame.")
        step = frame_sampling.native_step(video_fps, fpc, frame_step=self.frame_step, fps=self.fps,
                                          duration=self.duration)

        if self.filter_short_videos and len(vr) <= frame_sampling.span(step, fpc):
            warnings.warn(f"Skipping video of length {len(vr)}.")
            return [], None

        try:
            with _native_stderr_discarded():
                vr.seek(0)  # Go to start of video before sampling frames
        except Exception as e:
            logger.warning(f"Failed to decode video: {type(e).__name__}.")
            return [], None

        all_indices, clip_indices, pad_masks = [], [], []
        for i, (indices, n_real) in enumerate(frame_sampling.clip_indices(
                len(vr), fpc, step, num_clips=self.num_clips, random_start=self.random_clip_sampling,
                allow_clip_overlap=self.allow_clip_overlap)):
            if self.temporal_padding == "cycle" and n_real < fpc:
                # The segment the clip was cut from, as in `_sample_from_vr`: the whole video with overlapping clips
                # (a short clip starts at frame 0 then), else the clip's own partition.
                if self.allow_clip_overlap:
                    segment_start, segment_len = 0, len(vr)
                else:
                    partition = len(vr) // self.num_clips
                    segment_start, segment_len = i * partition, max(1, partition)
                phase = np.random.randint(segment_len) if self.random_clip_sampling else 0
                indices = segment_start + cyclic_clip_indices(segment_len, fpc, step, start=phase)
                n_real = fpc
            pad = np.arange(fpc) >= n_real
            if self.temporal_padding == "loop":
                indices, pad = loop_clip_indices(indices, n_real), np.zeros(fpc, dtype=bool)
            clip_indices.append(np.where(pad, -1, indices))
            pad_masks.append(pad)
            all_indices.extend(list(indices))
        return self._decode(vr, all_indices, clip_indices, pad_masks)

    def __len__(self):
        return len(self.samples)