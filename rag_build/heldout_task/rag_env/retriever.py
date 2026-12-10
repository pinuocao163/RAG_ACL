"""Dense E5 retrieval over the wiki-18 corpus (21M 100-word passages).

Flat (exhaustive) inner-product search over E5 embeddings stored as int8 with one scale per
passage (symmetric SQ8, 16 GB instead of 32 GB in fp16), so the index fits next to other
jobs on a shared GPU. Scores are dequantized exactly per row: s = scale_i * (q . code_i).
When its GPU is short of memory, the trailing rows can live on a second GPU (``spill_rows``);
shards split on chunk boundaries, so results do not depend on the split.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import torch

CORPUS_SUBDIR = "corpus/wiki18_100w"
EMBEDDINGS_FILE = "e5/wiki18_100w_e5-base-v2_int8.npy"
SCALES_FILE = "e5/wiki18_100w_e5-base-v2_scale.npy"
# Per GPU holding index rows: one dequantized fp16 chunk plus its fp16/fp32 score matrices.
WORKING_MEMORY_BYTES = 7 * 1024**3 // 2
ENCODER_MEMORY_BYTES = 1024**3
ENCODER_SUBDIR = "models/e5-base-v2"
QUERY_MAX_LENGTH = 128
SCORE_CHUNK_ROWS = 1_000_000
MAX_BATCH_QUERIES = 256
BATCH_WINDOW_SECONDS = 0.01


@dataclass(frozen=True)
class Passage:
    pid: int
    title: str
    text: str
    score: float

    def format(self) -> str:
        return f"(Title: {self.title}) {self.text}"


class Corpus:
    """Memory-mapped passage store: one UTF-8 blob plus int64 offsets."""

    def __init__(self, assets_dir: Path) -> None:
        root = assets_dir / CORPUS_SUBDIR
        self._offsets = np.load(root / "offsets.npy", mmap_mode="r")
        self._blob = np.memmap(root / "contents.bin", dtype=np.uint8, mode="r")
        self.size = int(self._offsets.shape[0] - 1)

    def get(self, pid: int) -> tuple[str, str]:
        start, end = int(self._offsets[pid]), int(self._offsets[pid + 1])
        contents = bytes(self._blob[start:end]).decode("utf-8", errors="replace")
        title, _, text = contents.partition("\n")
        return title.strip().strip('"'), text.strip()


def index_layout(assets_dir: Path) -> tuple[int, int]:
    """(rows, GPU bytes per row) of the index, from the .npy header only."""
    codes = np.load(assets_dir / EMBEDDINGS_FILE, mmap_mode="r")
    return int(codes.shape[0]), int(codes.shape[1]) * codes.itemsize + 2  # + fp16 scale


class DenseRetriever:
    def __init__(
        self, assets_dir: Path, device: str, spill_device: str | None = None, spill_rows: int = 0,
        *, stream_index: bool = False, score_chunk_rows: int = SCORE_CHUNK_ROWS,
    ) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        if score_chunk_rows < MAX_BATCH_QUERIES:
            raise ValueError("The score chunk must contain at least 256 rows")
        self.device = torch.device(device)
        self.score_chunk_rows = score_chunk_rows
        self.corpus = Corpus(assets_dir)
        encoder_dir = assets_dir / ENCODER_SUBDIR
        self.tokenizer = AutoTokenizer.from_pretrained(encoder_dir)
        self.encoder = (
            AutoModel.from_pretrained(encoder_dir, torch_dtype=torch.float16).to(self.device).eval()
        )
        started = time.time()
        host = np.load(assets_dir / EMBEDDINGS_FILE, mmap_mode="r")
        scales = np.load(assets_dir / SCALES_FILE, mmap_mode="r")
        if host.shape[0] != self.corpus.size:
            raise RuntimeError(
                f"embedding rows {host.shape[0]} != corpus size {self.corpus.size}"
            )
        split = host.shape[0] - spill_rows
        if spill_rows and (spill_device is None or split % SCORE_CHUNK_ROWS or split < 0):
            raise ValueError(f"invalid index spill of {spill_rows} rows to {spill_device}")
        # (first row, int8 codes, fp16 scales); shards can reside on CUDA or in host memory.
        self.shards: list[tuple[int, torch.Tensor, torch.Tensor]] = []
        if stream_index:
            if spill_rows:
                raise ValueError("A streamed index cannot also spill onto the LLM GPU")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                # The memory map is read-only. Search copies each chunk before dequantizing it.
                self.shards.append((0, torch.from_numpy(host), torch.from_numpy(np.array(scales)).half()))
        else:
            for shard_device, start, end in ((device, 0, split), (spill_device, split, host.shape[0])):
                if end > start:
                    self.shards.append(self._load_shard(host, scales, torch.device(shard_device),
                                                        start, end))
            for _, codes, _ in self.shards:
                torch.cuda.synchronize(codes.device)
        # Accumulate query-passage dot products in fp32.
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        self.load_seconds = time.time() - started

    @staticmethod
    def _load_shard(host: np.ndarray, scales: np.ndarray, device: torch.device, start: int,
                    end: int) -> tuple[int, torch.Tensor, torch.Tensor]:
        import torch

        rows = end - start
        free, _ = torch.cuda.mem_get_info(device)
        needed = rows * host.shape[1] + WORKING_MEMORY_BYTES
        if free < needed:
            raise RuntimeError(
                f"retriever GPU {device} has {free / 2**30:.1f} GiB free; needs "
                f"{needed / 2**30:.1f} GiB for {rows} index rows (shared GPU is busy)"
            )
        codes = torch.empty((rows, host.shape[1]), dtype=torch.int8, device=device)
        with warnings.catch_warnings():
            # The read-only memmaps are only copied to the GPU, never written through.
            warnings.simplefilter("ignore", UserWarning)
            for row in range(start, end, SCORE_CHUNK_ROWS):
                stop = min(row + SCORE_CHUNK_ROWS, end)
                codes[row - start : stop - start].copy_(torch.from_numpy(host[row:stop]))
            shard_scales = torch.from_numpy(np.array(scales[start:end])).to(device).half()
        return start, codes, shard_scales

    def encode_queries(self, queries: list[str]) -> torch.Tensor:
        import torch

        with torch.inference_mode():
            batch = self.tokenizer(
                [f"query: {q}" for q in queries],
                max_length=QUERY_MAX_LENGTH,
                padding=True,
                truncation=True,
                return_tensors="pt",
            ).to(self.device)
            hidden = self.encoder(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
            return torch.nn.functional.normalize(pooled.float(), dim=-1).half()

    def search(self, queries: list[str], k: int) -> list[list[Passage]]:
        import torch

        with torch.inference_mode():
            query_emb = self.encode_queries(queries)
            best_scores = best_ids = None
            for offset, codes, scales in self.shards:
                score_device = self.device if codes.device.type == "cpu" else codes.device
                shard_emb = query_emb.to(score_device)
                for start in range(0, codes.shape[0], self.score_chunk_rows):
                    end = start + self.score_chunk_rows
                    chunk_codes = codes[start:end].to(score_device)
                    chunk_scales = scales[start:end, None].to(score_device)
                    chunk = chunk_codes.half().mul_(chunk_scales)
                    scores = (shard_emb @ chunk.T).float()
                    top_scores, top_idx = scores.topk(k, dim=1)
                    top_scores = top_scores.to(self.device)
                    top_idx = top_idx.to(self.device) + offset + start
                    if best_scores is None:
                        best_scores, best_ids = top_scores, top_idx
                    else:
                        merged_scores = torch.cat([best_scores, top_scores], dim=1)
                        merged_ids = torch.cat([best_ids, top_idx], dim=1)
                        best_scores, order = merged_scores.topk(k, dim=1)
                        best_ids = merged_ids.gather(1, order)
            scores_cpu, ids_cpu = best_scores.cpu().tolist(), best_ids.cpu().tolist()
            results = []
            for row_scores, row_ids in zip(scores_cpu, ids_cpu):
                row = []
                for score, pid in zip(row_scores, row_ids):
                    title, text = self.corpus.get(pid)
                    row.append(Passage(pid=pid, title=title, text=text, score=float(score)))
                results.append(row)
            return results



class RetrievalService:
    """Collects concurrent requests into GPU batches; search runs off the event loop."""

    def __init__(self, retriever: DenseRetriever) -> None:
        self.retriever = retriever
        self._queue: asyncio.Queue = asyncio.Queue()
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        self._task: asyncio.Task | None = None
        self.batches = 0
        self.queries = 0
        self.failures = 0  # failed search batches (infrastructure, see LLMService.failures)

    def start(self) -> None:
        self._task = asyncio.get_running_loop().create_task(self._loop())

    async def search(self, queries: list[str], k: int) -> list[list[Passage]]:
        future = asyncio.get_running_loop().create_future()
        await self._queue.put((queries, k, future))
        return await future

    async def _loop(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            pending = [await self._queue.get()]
            await asyncio.sleep(BATCH_WINDOW_SECONDS)
            while not self._queue.empty() and sum(len(p[0]) for p in pending) < MAX_BATCH_QUERIES:
                pending.append(self._queue.get_nowait())
            flat = [q for queries, _, _ in pending for q in queries]
            max_k = max(k for _, k, _ in pending)
            try:
                rows = await loop.run_in_executor(self._executor, self.retriever.search, flat, max_k)
            except Exception as exc:  # noqa: BLE001 - surface to every waiting caller
                self.failures += 1
                for _, _, future in pending:
                    if not future.done():
                        future.set_exception(exc)
                continue
            self.batches += 1
            self.queries += len(flat)
            offset = 0
            for queries, k, future in pending:
                chunk = [row[:k] for row in rows[offset : offset + len(queries)]]
                offset += len(queries)
                if not future.done():
                    future.set_result(chunk)

    async def close(self) -> None:
        if self._task is not None:
            self._task.cancel()
        self._executor.shutdown(wait=False, cancel_futures=True)
