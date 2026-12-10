"""Splits the two GPUs (shared with other jobs) between vLLM and the exact E5 index.

vLLM always runs on CUDA device 0 and the retriever on CUDA device 1. Before CUDA is
initialized, this module decides which physical GPU plays which role (by reordering
``CUDA_VISIBLE_DEVICES``), how many trailing index rows spill onto the LLM's GPU when the
retriever's GPU is short of memory, and how much memory vLLM may take. While neither layout
fits, it waits. Placement changes memory layout and KV-cache size only, never retrieval
scores, generations or the budget.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, replace

from .llm import GPU_MEMORY_MARGIN_BYTES, MAX_GPU_MEMORY_UTILIZATION, MIN_LLM_MEMORY_BYTES
from .retriever import ENCODER_MEMORY_BYTES, SCORE_CHUNK_ROWS, WORKING_MEMORY_BYTES

GIB = 1024**3
CUDA_CONTEXT_BYTES = GIB // 2
POLL_SECONDS = 30
MAX_WAIT_SECONDS = 2 * 3600
LOG_EVERY_POLLS = 10


@dataclass(frozen=True)
class GPUState:
    index: int  # NVML index (PCI bus order)
    uuid: str  # without the "GPU-" prefix, as torch reports it
    free: int
    total: int


@dataclass(frozen=True)
class Placement:
    llm_gpu: GPUState
    retriever_gpu: GPUState
    llm_memory_bytes: int
    spill_rows: int  # trailing index rows stored on the LLM's GPU
    stream_index: bool = False

    @property
    def llm_gpu_memory_utilization(self) -> float:
        return round(self.llm_memory_bytes / self.llm_gpu.total, 3)

    def describe(self) -> str:
        return (
            f"vLLM on GPU {self.llm_gpu.index} ({self.llm_gpu.free / GIB:.1f} GiB free, "
            f"budget {self.llm_memory_bytes / GIB:.1f} GiB), index on GPU "
            f"{self.retriever_gpu.index} ({self.retriever_gpu.free / GIB:.1f} GiB free)"
            + (f", {self.spill_rows} rows spilled to GPU {self.llm_gpu.index}" if self.spill_rows
               else "")
            + (", index chunks streamed from host memory" if self.stream_index else "")
        )


def plan(gpus: list[GPUState], index_rows: int, row_bytes: int) -> Placement | None:
    """Best feasible layout: no spill first, then the largest vLLM budget; None if none fits."""
    best = None
    for llm_gpu in gpus:
        for retriever_gpu in gpus:
            if retriever_gpu is llm_gpu:
                continue
            room = (retriever_gpu.free - CUDA_CONTEXT_BYTES - GPU_MEMORY_MARGIN_BYTES
                    - ENCODER_MEMORY_BYTES - WORKING_MEMORY_BYTES)
            if room < 0:
                continue
            home_rows = min(index_rows, room // row_bytes)
            if home_rows < index_rows:
                # Shard boundaries on chunk boundaries keep every score computation unchanged.
                home_rows = home_rows // SCORE_CHUNK_ROWS * SCORE_CHUNK_ROWS
            spill_rows = index_rows - home_rows
            spill_bytes = spill_rows * row_bytes + WORKING_MEMORY_BYTES if spill_rows else 0
            llm_bytes = min(
                int(MAX_GPU_MEMORY_UTILIZATION * llm_gpu.total),
                llm_gpu.free - CUDA_CONTEXT_BYTES - GPU_MEMORY_MARGIN_BYTES - spill_bytes,
            )
            if llm_bytes < MIN_LLM_MEMORY_BYTES:
                continue
            candidate = Placement(llm_gpu, retriever_gpu, llm_bytes, spill_rows)
            if best is None or (spill_rows == 0, llm_bytes) > (best.spill_rows == 0,
                                                                best.llm_memory_bytes):
                best = candidate
    return best


def visible_gpus() -> list[GPUState]:
    try:
        import pynvml
    except ImportError:
        from vllm.third_party import pynvml

    pynvml.nvmlInit()
    try:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        indices = ([int(i) for i in visible.split(",")] if visible
                   else list(range(pynvml.nvmlDeviceGetCount())))
        gpus = []
        for index in indices:
            handle = pynvml.nvmlDeviceGetHandleByIndex(index)
            memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
            uuid = pynvml.nvmlDeviceGetUUID(handle)
            uuid = (uuid.decode() if isinstance(uuid, bytes) else uuid).removeprefix("GPU-")
            gpus.append(GPUState(index, uuid, memory.free, memory.total))
        return gpus
    finally:
        pynvml.nvmlShutdown()


def wait_for_placement(index_rows: int, row_bytes: int, *, allow_host_index: bool = False) -> Placement:
    """Plan a layout (waiting while the GPUs are too busy) and expose it as CUDA devices 0/1.

    Must run before anything initializes CUDA in this process.
    """
    deadline = time.time() + MAX_WAIT_SECONDS
    polls = 0
    while True:
        gpus = visible_gpus()
        if len(gpus) < 2:
            raise RuntimeError(f"needs 2 visible GPUs, found {len(gpus)}")
        placement = plan(gpus, index_rows, row_bytes)
        if placement is None and allow_host_index:
            streaming = plan(gpus, min(index_rows, SCORE_CHUNK_ROWS), row_bytes)
            if streaming is not None and not streaming.spill_rows:
                placement = replace(streaming, stream_index=True)
        if placement is not None:
            break
        free = ", ".join(f"GPU {g.index}: {g.free / GIB:.1f}" for g in gpus)
        if time.time() > deadline:
            raise RuntimeError(f"GPUs stayed too busy for {MAX_WAIT_SECONDS // 60} min "
                               f"(free GiB {free})")
        if polls % LOG_EVERY_POLLS == 0:
            print(f"[rag-eval] GPUs busy (free GiB {free}); waiting for room", flush=True)
        polls += 1
        time.sleep(POLL_SECONDS)
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = f"{placement.llm_gpu.index},{placement.retriever_gpu.index}"
    return placement


def check_devices(placement: Placement) -> None:
    """Verify that CUDA devices 0/1 are the planned physical GPUs."""
    import torch

    for cuda_index, gpu in enumerate((placement.llm_gpu, placement.retriever_gpu)):
        actual = str(torch.cuda.get_device_properties(cuda_index).uuid)
        if actual != gpu.uuid:
            raise RuntimeError(
                f"CUDA device {cuda_index} is GPU-{actual}, planned GPU-{gpu.uuid}; CUDA was "
                "initialized before placement"
            )
