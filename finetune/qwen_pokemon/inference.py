"""Batch concurrent battle decisions through a single language-model forward pass."""
from __future__ import annotations

import asyncio


class Batcher:
    def __init__(self, model, tokenizer, device: str, max_batch: int = 64):
        self.model, self.tok, self.device, self.max_batch = model, tokenizer, device, max_batch
        self.digit_ids = [tokenizer.convert_tokens_to_ids(str(d)) for d in range(1, 10)]
        self.queue: asyncio.Queue | None = None
        self.task: asyncio.Task | None = None
        self.decisions = 0

    def prompt(self, text: str) -> str:
        return self.tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                            add_generation_prompt=True, enable_thinking=False)

    async def ask(self, text: str, n: int) -> int:
        if not 1 <= n <= 9:
            raise ValueError("Only 1–9 numbered options are supported")
        if self.queue is None:
            self.queue = asyncio.Queue()
            self.task = asyncio.get_running_loop().create_task(self._loop())
        future = asyncio.get_running_loop().create_future()
        await self.queue.put((text, n, future))
        return await future

    async def _loop(self):
        import torch
        while True:
            items = [await self.queue.get()]
            await asyncio.sleep(0.005)
            while not self.queue.empty() and len(items) < self.max_batch:
                items.append(self.queue.get_nowait())
            try:
                batch = self.tok([self.prompt(t) for t, _, _ in items],
                                 return_tensors="pt", padding=True).to(self.device)
                with torch.inference_mode():
                    logits = self.model(**batch, logits_to_keep=1).logits[:, -1, :]
                digits = logits[:, self.digit_ids].float()
                for row, (_, count, future) in zip(digits, items):
                    if not future.done():
                        future.set_result(int(row[:count].argmax()))
                self.decisions += len(items)
            except Exception as exc:
                # Avoid leaving battles waiting indefinitely after a CUDA/model error.
                for _, _, future in items:
                    if not future.done():
                        future.set_exception(exc)
                while self.queue is not None and not self.queue.empty():
                    _, _, future = self.queue.get_nowait()
                    if not future.done():
                        future.set_exception(exc)
                raise
