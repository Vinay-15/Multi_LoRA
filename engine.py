"""The engine: a fixed number of rows on the GPU, and a loop that keeps them busy.

  continuous  a finished request leaves at once, and a waiting one takes its row at the next step
  static      a batch starts together, and nobody new gets in until ALL of it has finished

Every call to step() does ONE thing:
  join    run the prompts of new requests (prefill), which gives each of them its first token, or
  decode  give every running request one more token
After a join there is always a decode, so new arrivals can't keep the running requests waiting.
"""
import time
from collections import deque

import torch

from model import KVCache, RowCache


class Request:
    def __init__(self, ids, slot=0, max_new=256):
        self.ids = ids                  # prompt tokens
        self.slot = slot                # which adapter (0 = base model)
        self.max_new = max_new
        self.out = []                   # answer tokens so far
        self.cancelled = False


class Engine:
    def __init__(self, model, lora, rows=32, max_len=2048, stop=(), static=False, prefill_tokens=2048):
        w = model.embed_tokens.weight
        self.model, self.lora, self.stop, self.static = model, lora, set(stop), static
        self.device, self.dtype, self.max_len = w.device, w.dtype, max_len
        self.prefill_tokens = prefill_tokens        # most prompt tokens per prefill, padding included
        self.waiting = deque()                      # first come, first served
        self.rows = [None] * rows                   # the request in each row, or None
        self.cache = RowCache(model.cfg, rows, max_len, w.device, w.dtype)
        self.may_join = True                        # False right after a join
        self.rebind = False                         # do the rows need their adapters picked again?
        self.log = []                               # (kind, milliseconds, requests), for /stats

    def submit(self, req):
        if not req.ids or req.max_new < 1 or len(req.ids) + req.max_new > self.max_len:
            raise ValueError(f"{len(req.ids)} prompt + {req.max_new} new tokens; the limit is {self.max_len}")
        self.waiting.append(req)

    def busy(self):
        return bool(self.waiting) or any(self.rows)

    @torch.inference_mode()
    def step(self):
        """One round. Returns [(request, token or None, finished)]."""
        events = []
        for row, req in enumerate(self.rows):
            if req and req.cancelled:
                self.leave(row)
        if self.may_join and (not self.static or not any(self.rows)):
            while self.join(events) and self.static:        # static fills the whole empty batch at once
                pass
        self.may_join = not events
        if events:                                  # hand out the first tokens now, not after a decode
            return events
        if any(self.rows):
            self.decode(events)
        return events

    def join(self, events):
        """Move waiting requests into free rows: prefill their prompts together. False if nobody could join."""
        free = [i for i, req in enumerate(self.rows) if req is None]
        new, longest = [], 0
        while self.waiting and len(new) < len(free):
            if self.waiting[0].cancelled:
                self.waiting.popleft()
                continue
            T = max(longest, len(self.waiting[0].ids))
            if new and T * (len(new) + 1) > self.prefill_tokens:
                break
            longest = T
            new.append(self.waiting.popleft())
        if not new:
            return False
        t0 = time.perf_counter()

        # Pad on the RIGHT. A token only looks left, so real tokens never see the padding.
        rows, lengths = free[:len(new)], [len(req.ids) for req in new]
        ids = torch.tensor([req.ids + [0] * (longest - len(req.ids)) for req in new], device=self.device)
        small = KVCache(self.model.cfg, len(new), longest, self.device, self.dtype)
        self.lora.use_rows([req.slot for req in new])
        x = self.model.hidden(ids, small)
        last = x[torch.arange(len(new)), torch.tensor(lengths) - 1]         # each prompt's own last token
        first = self.model.logits(last).argmax(-1)

        # Copy the new K and V into the big cache. The padding goes along, but the mask hides it.
        self.cache.k[:, rows, :, :longest] = small.k
        self.cache.v[:, rows, :, :longest] = small.v
        for row, req, n, token in zip(rows, new, lengths, first.tolist()):
            self.rows[row], self.cache.lengths[row] = req, n
            self.emit(row, token, events)
        self.rebind = True
        self.log.append(("join", 1000 * (time.perf_counter() - t0), len(new)))
        return True

    def decode(self, events):
        """One token for every row. Empty rows run too, and their output is ignored."""
        t0 = time.perf_counter()
        if self.rebind:                                                     # row i must use row i's adapter
            self.lora.use_rows([req.slot if req else 0 for req in self.rows])
            self.rebind = False
        tokens = torch.tensor([[req.out[-1] if req else 0] for req in self.rows], device=self.device)
        nxt = self.model(tokens, self.cache, last_only=True)[:, -1].argmax(-1).tolist()
        running = [row for row, req in enumerate(self.rows) if req]
        for row in running:
            self.emit(row, nxt[row], events)
        self.log.append(("decode", 1000 * (time.perf_counter() - t0), len(running)))

    def emit(self, row, token, events):
        req = self.rows[row]
        stopped = token in self.stop
        if not stopped:
            req.out.append(token)
        finished = stopped or len(req.out) >= req.max_new
        events.append((req, None if stopped else token, finished))
        if finished:
            self.leave(row)

    def leave(self, row):
        self.rows[row] = None
        self.cache.lengths[row] = 0
