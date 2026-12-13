"""vLLM >= 0.32 adapter for hybrid state-space models (Qwen4-35B-A3B / Qwen4Exp: Gated-DeltaNet layers, sparse-attention
layers with an indexer, PLE short convolution, n-gram embeddings), driven by gcpu. Boot-time only.

vLLM's own Worker does the setup the way its engine would (model, KV caches for every cache group, attention
groups, block tables, model state). gcpu then captures its own graphs:

  DECODE(B)          B rows of one token (padding rows point at the null block 0)
  PREFILL_FRESH(PxT) P rows, exactly T tokens each, no prior state (prompts' first chunks)
  PREFILL_CONT(PxT)  P rows, exactly T tokens each, continuing the rows' recurrent states

Inside each captured step, vLLM's attention-metadata builders run (model_state.prepare_attn): their CPU-side results
are constants of the graph's shape, and their GPU work (state-index copies, the indexer's derived tensors) is
recorded and re-run at every replay from the base buffers that gcpu's GPU scheduler writes:
input ids (int32), positions, query_start_loc, seq_lens, one block table per cache group, one slot-mapping row per
group, the n-gram context (tokens before each row's first input), logits rows.

Cache groups: exactly one paged group (attention KV, many blocks per request); every other group needs one block
per request (recurrent states, short-conv states, circular buffers). gcpu reserves those blocks statically per slot.
"""
import ctypes
import os
import tempfile

import numpy as np
import torch

from ..engine import GRAPH_DECODE, GRAPH_DRAFT, GRAPH_PREFILL_CONT, GRAPH_PREFILL_FRESH, GRAPH_VERIFY
from .common import capture_raw

GRAPH_KINDS = (GRAPH_DECODE, GRAPH_PREFILL_FRESH, GRAPH_PREFILL_CONT, GRAPH_VERIFY, GRAPH_DRAFT)


def _exact_fp8_engram_reduce():
    """vLLM shards the n-gram (engram) embedding tables over the TP group and sums the ranks' lookups; for FP8 tables
    it all-reduces the raw bytes as int8, which only NCCL can do (NCCL inside gcpu's loop is refused). Every row has
    one owner (the other ranks contribute zeros), so the bytes are summed exactly as int16 values widened to fp32
    on vLLM's custom all-reduce instead."""
    import vllm.models.qwen4_exp.common.ngram_embedding as ne
    for cls in vars(ne).values():
        if isinstance(cls, type) and "_reduce_etp_embeddings" in vars(cls) and not getattr(cls, "_gcpu_exact", False):
            orig = cls._reduce_etp_embeddings

            def reduce(self, embeddings, _orig=orig):
                if self.tp_size > 1 and embeddings.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
                    w = embeddings.contiguous().view(torch.int16).to(torch.float32)
                    return self.parallel_group.all_reduce(w).to(torch.int16).view(embeddings.dtype)
                return _orig(self, embeddings)
            cls._reduce_etp_embeddings = reduce
            cls._gcpu_exact = True


class VLLM32Adapter:
    name = "vllm32"
    mixed_rows = 1                  # one prefill row per step (exact sizes)

    def __init__(self, model_path, dtype="bfloat16", max_model_len=4096, nslots=32, max_rows=32, max_tokens=2048,
                 tp=1, rank=0, dist_init=None, tokenizer=None, gpu_memory_utilization=0.85, spec_k=0, max_logits=None,
                 mtp=False, **_):
        self.model_path, self.dtype_name = model_path, dtype
        self.max_model_len, self.nslots, self.max_rows, self.max_tokens = max_model_len, nslots, max_rows, max_tokens
        self.tp, self.rank, self.dist_init = tp, rank, dist_init
        self.tokenizer = tokenizer or (os.path.join(model_path, "tokenizer-compat")
                                       if os.path.isdir(os.path.join(model_path, "tokenizer-compat")) else model_path)
        self.gpu_memory_utilization = gpu_memory_utilization
        # spec_k > 0: speculative decoding (vLLM's MTP config: each recurrent-state group keeps 1 + spec_k state blocks
        # per request, VERIFY graphs run spec-decode rows; the target exposes the MTP hidden states)
        self.spec_k = spec_k
        self.mtp = bool(mtp and spec_k)                 # draft with the model's MTP head (else: gcpu's n-gram drafts)
        self.max_logits_req = max_logits
        self._keep, self._ib = [], {}

    # ---- load: what vLLM's EngineCore + Worker do, in this process ------------------------------------------
    @torch.inference_mode()
    def load(self):
        from vllm.config import set_current_vllm_config
        from vllm.engine.arg_utils import EngineArgs
        from vllm.v1.attention.backends.utils import resolve_kv_cache_layout
        from vllm.v1.core.kv_cache_utils import get_kv_cache_configs
        from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs
        from vllm.v1.worker.gpu_worker import Worker
        args = EngineArgs(model=self.model_path, tokenizer=self.tokenizer, dtype=self.dtype_name,
                          max_model_len=self.max_model_len, max_num_seqs=self.max_rows,
                          max_num_batched_tokens=self.max_tokens, enable_prefix_caching=False, seed=0,
                          limit_mm_per_prompt={"image": 0, "video": 0},
                          gpu_memory_utilization=self.gpu_memory_utilization, tensor_parallel_size=self.tp,
                          # the builders allocate their capture buffers only with full graphs enabled; gcpu captures
                          # its own graphs and never runs vLLM's capture
                          compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY"},
                          # GCPU_KV_BLOCK: tokens per attention KV page (vLLM pads small attention pages up to the
                          # recurrent-state page size; a larger block packs more tokens into each page)
                          **({"block_size": int(os.environ["GCPU_KV_BLOCK"])} if os.environ.get("GCPU_KV_BLOCK") else {}),
                          **({"speculative_config": {"method": ("mtp" if self.mtp else "ngram"), "num_speculative_tokens": self.spec_k,
                           "prompt_lookup_max": max(3, self.spec_k), "prompt_lookup_min": 2}}
                             if self.spec_k else {}))
        self.cfg = cfg = args.create_engine_config()
        cfg.parallel_config.rank = self.rank        # vLLM keys its compile cache by rank
        self._cfg_ctx = set_current_vllm_config(cfg)
        self._cfg_ctx.__enter__()
        if self.tp > 1:
            _exact_fp8_engram_reduce()
        if self.dist_init is None:
            fd, path = tempfile.mkstemp(prefix="gcpu_dist_"); os.close(fd); os.unlink(path)
            self.dist_init = f"file://{path}"
        w = self.worker = Worker(vllm_config=cfg, local_rank=self.rank, rank=self.rank,
                                 distributed_init_method=self.dist_init, is_driver_worker=self.rank == 0)
        w.init_device()
        w.load_model()
        register_all_kvcache_specs(cfg)
        spec = w.get_kv_cache_spec()
        layout = resolve_kv_cache_layout(cfg, [w.get_supported_kv_cache_layouts()], list(spec.values()))
        w.set_kv_cache_layout(layout.name)
        avail = w.determine_available_memory()
        if self.tp > 1:                             # every rank must get the same number of blocks
            import torch.distributed as dist
            from vllm.distributed.parallel_state import get_world_group
            t = torch.tensor([avail], dtype=torch.int64)
            dist.all_reduce(t, op=dist.ReduceOp.MIN, group=get_world_group().cpu_group)
            avail = int(t.item())
            self.cpu_group = get_world_group().cpu_group
        if os.environ.get("GCPU_KV_TOKENS"):  # LOCAL PATCH: cap the KV pool (tokens) to leave device headroom
            per_tok = sum(s.page_size_bytes for s in spec.values()) / cfg.cache_config.block_size
            avail = min(avail, int(int(os.environ["GCPU_KV_TOKENS"]) * per_tok))
        kvc = get_kv_cache_configs(cfg, [spec], [avail])[0]
        kvc.kv_cache_layout = cfg.cache_config.kv_cache_layout
        w.initialize_from_config(kvc)
        self.mr = mr = w.model_runner
        if self.spec_k and not self.mtp and not hasattr(mr.model_state, "num_accepted_tokens_gpu"):
            # LOCAL PATCH: ngram spec-decode on DENSE models. The hybrid (Qwen4-style) model state provides a
            # device-side accepted-tokens buffer that dense states lack; provide one (dense paged attention
            # ignores it; the gcpu engine uses it for the accepted offset).
            mr.model_state.num_accepted_tokens_gpu = torch.ones(
                self.max_tokens, dtype=torch.int32, device=mr.device)
        self.device = mr.device
        self.vocab = cfg.model_config.get_vocab_size()
        if self.tp > 1:
            self._setup_tp(cfg)
            self.lg_off = self.rank * self._vper           # this rank's vocabulary shard (no gather: gcpu merges)
            self.lg_width, self.lg_stride = max(0, min(self._vper, self.vocab - self.lg_off)), self._vper
        else:
            self.lg_off, self.lg_width, self.lg_stride = 0, self.vocab, self.vocab
        self._groups()
        G, T = len(self.groups), self.max_tokens
        self.SM = torch.full((G, T), -1, dtype=torch.int64, device=self.device)   # slot mapping row per group
        self.logits_idx = torch.zeros(T, dtype=torch.long, device=self.device)
        self.max_logits = max(self.max_rows, self.max_logits_req or 0)
        self.logits = torch.zeros(self.max_logits, self.lg_stride, dtype=torch.float32, device=self.device)
        if self.mtp:
            self._setup_mtp(cfg)
        self.stream = torch.cuda.Stream()
        self.pool = torch.cuda.graph_pool_handle()
        self.kv_bytes = sum(t.size for t in kvc.kv_cache_tensors[:1])
        self.backend = sorted({type(g.backend).__name__ if not isinstance(g.backend, type) else g.backend.__name__
                               for grp in mr.attn_groups for g in grp})

    def _groups(self):
        """Classify the cache groups: one paged group, the rest one block per request."""
        from vllm.v1.kv_cache_interface import UniformTypeKVCacheSpecs
        mr, cfg = self.mr, self.cfg
        kc = mr.kv_cache_config
        self.num_blocks = self.nblocks = kc.num_blocks
        self.groups, paged = [], []
        for g, grp in enumerate(kc.kv_cache_groups):
            sp = grp.kv_cache_spec
            inner = sp.first_spec if isinstance(sp, UniformTypeKVCacheSpecs) else sp
            n = sp.max_num_blocks_per_req(cfg, cfg.model_config.max_model_len)
            name = type(inner).__name__
            kind = ("circular" if name == "CircularBufferSpec" else
                    "state" if "Mamba" in name or "ShortConv" in name else "paged")
            if kind != "paged" and n != (1 + self.spec_k if kind == "state" else 1):
                raise NotImplementedError(f"cache group {g} ({name}): {n} blocks per request, expected "
                                          f"{1 + self.spec_k if kind == 'state' else 1}")
            self.groups.append(dict(g=g, kind=kind, block_size=sp.block_size, width=mr.block_tables.input_block_tables[g].shape[1],
                                    nblk=n if kind != "paged" else 0, layers=len(grp.layer_names),
                                    bt=mr.block_tables.input_block_tables[g], spec=name))
            if kind == "paged":
                paged.append(g)
        if len(paged) != 1:
            raise NotImplementedError(f"gcpu hybrid mode needs exactly one paged cache group, found {len(paged)}")
        self.pg = paged[0]
        self.fixed = [d for d in self.groups if d["kind"] != "paged"]
        pgd = self.groups[self.pg]
        self.block_size, self.max_blocks_per_seq = pgd["block_size"], pgd["width"]

    # ---- capture --------------------------------------------------------------------------------------------------
    def _input_batch(self, kind, size, rows):
        from vllm.v1.worker.gpu.input_batch import InputBatch
        L = self.cfg.model_config.max_model_len
        ib = InputBatch.make_dummy(num_reqs=rows, num_tokens=size, input_buffers=self.mr.input_buffers, is_padding=False)
        if kind == GRAPH_DECODE:
            ib.seq_lens_cpu_upper_bound = torch.full((rows,), L, dtype=torch.int32)
            ib.is_prefilling_np = np.zeros(rows, dtype=np.bool_); ib.max_query_len = 1
            if self.spec_k:                               # spec-decode rows without drafts: the only path that
                ib.num_draft_tokens_per_req = np.zeros(rows, dtype=np.int32)   # applies the accepted offset
                ib.num_scheduled_tokens = np.ones(rows, dtype=np.int32)
        elif kind == GRAPH_VERIFY:                        # rows x (1 + q - 1 drafts), every row a spec-decode row
            q = size // rows
            ib.seq_lens_cpu_upper_bound = torch.full((rows,), L, dtype=torch.int32)
            ib.is_prefilling_np = np.zeros(rows, dtype=np.bool_); ib.max_query_len = q
            ib.num_draft_tokens_per_req = np.full(rows, q - 1, dtype=np.int32)
            ib.num_scheduled_tokens = np.full(rows, q, dtype=np.int32)
        else:                                             # rows x T tokens each, exactly
            fresh, T = kind == GRAPH_PREFILL_FRESH, size // rows
            ib.seq_lens_cpu_upper_bound = torch.full((rows,), T if fresh else L, dtype=torch.int32)
            ib.is_prefilling_np = np.ones(rows, dtype=np.bool_); ib.has_prefill = True; ib.decode_graph_eligible = False
            ib.max_query_len = T
            ib.num_computed_tokens_np = np.full(rows, 0 if fresh else L - T, dtype=np.int32)
        return ib

    def _step(self, kind, size, rows):
        """The captured step: the builders' per-step work, the model's derived inputs, the model, logits."""
        from vllm.config.compilation import CUDAGraphMode
        from vllm.forward_context import BatchDescriptor, set_forward_context
        from vllm.v1.worker.gpu.attn_utils import build_slot_mappings_by_layer
        mr, ms = self.mr, self.mr.model_state
        ib = self._ib[(kind, size, rows)]
        bts = tuple(t[:rows] for t in mr.block_tables.input_block_tables)
        # VERIFY: for_capture=False so the model state passes the spec-decode rows (CPU constant of the shape) and
        # num_accepted_tokens (a GPU gather of its all-ones buffer: gcpu rotates the state blocks instead)
        # With speculation the recurrent groups keep 1 + k state blocks: a spec-decode row reads its recurrent
        # state from column num_accepted - 1 and its conv window at offset num_accepted - 1 of column 0 (vLLM's
        # scheme; gcpu writes num_accepted per row into the model state's buffer, which prepare_attn gathers).
        spec_rows = kind == GRAPH_VERIFY or (kind == GRAPH_DECODE and self.spec_k)
        md = ms.prepare_attn(ib, CUDAGraphMode.FULL if kind in (GRAPH_DECODE, GRAPH_VERIFY) else CUDAGraphMode.NONE, bts,
                             self.SM[:, :size], mr.attn_groups, mr.kv_cache_config,
                             for_capture=kind == GRAPH_DECODE and not spec_rows)
        ids = mr.input_buffers.input_ids[:size]
        inputs = {"input_ids": ids, "positions": mr.input_buffers.positions[:size], "inputs_embeds": None,
                  "intermediate_tensors": None}
        if ms.rope_state is not None:                     # M-RoPE: text positions in every section
            pos3 = ms.rope_state.get_positions(size)
            pos3.copy_(mr.input_buffers.positions[:size].unsqueeze(0).expand_as(pos3))
            inputs["positions"] = pos3
        if getattr(ms, "uses_ngram_embedding", False):
            # the n-gram kernel binary-searches the WHOLE buffer (num_reqs = its length - 1): unused capacity must
            # be trailing zero-length requests (vLLM's nvidia model state does the same), never stale entries
            pq, qsl = ms.ple_query_start_loc, mr.input_buffers.query_start_loc
            pq[:rows + 1].copy_(qsl[:rows + 1])
            pq[rows + 1:].copy_(qsl[rows:rows + 1].expand(pq.shape[0] - rows - 1))
            inputs.update(query_start_loc=ms.ple_query_start_loc, ngram_context=ms.ngram_context)
        if getattr(ms, "supports_mm_inputs", False):
            ms.inputs_embeds[:size] = mr.model.embed_input_ids(ids)
            inputs["inputs_embeds"] = ms.inputs_embeds[:size]; inputs["input_ids"] = None
        with set_forward_context(md, self.cfg, num_tokens=size, cudagraph_runtime_mode=CUDAGraphMode.NONE,
                                 batch_descriptor=BatchDescriptor(num_tokens=size),
                                 slot_mapping=build_slot_mappings_by_layer(self.SM[:, :size], mr.kv_cache_config),
                                 is_padding=mr.input_buffers.is_padding[:size]):
            h = mr.model(**inputs)
            if isinstance(h, tuple):
                h = h[0]
            # logits first: the model's output hidden states live in the hyper-connection mixer's workspace,
            # which the MTP head's own mixer reuses
            nlog = size if kind == GRAPH_VERIFY else rows     # VERIFY: every token's logits; else one per row
            hs = h[self.logits_idx[:nlog]]
            if self.tp == 1:
                lg = mr.model.compute_logits(hs)[:, :self.vocab]
            else:                                             # this rank's vocabulary shard, no collective
                lm = self._lm()[0]
                lg = lm.quant_method.apply(lm, hs, bias=None)
            self.logits[:nlog].copy_(lg.float())
            if self.mtp:
                # MTP catch-up: the draft layer's KV for every token of the step, from the target's multi-stream
                # hidden states and the next token in the row (a row's last token gets its real next token in
                # the first draft replay of the next VERIFY step, which redoes that position)
                self.d_chid[:size].copy_(mr.model.get_mtp_target_hidden_states()[:size])
                self.draft(input_ids=torch.roll(ids, -1), positions=inputs["positions"], hidden_states=self.d_chid[:size])

    def dummy(self, kind, size, rows):
        """Harmless inputs for warm-up, capture and timing: padding everywhere (null block, PAD slots)."""
        b = self.mr.input_buffers
        b.input_ids.zero_(); b.positions.zero_(); b.is_padding.fill_(True)
        per = 1 if kind == GRAPH_DECODE else size // rows
        q = torch.arange(rows + 1, dtype=torch.int32, device=self.device) * per
        b.query_start_loc.fill_(int(q[-1])); b.query_start_loc[:rows + 1] = q
        b.seq_lens.zero_(); b.seq_lens[:rows] = per
        for t in self.mr.block_tables.input_block_tables:
            t.zero_()
        self.SM.fill_(-1)
        self.logits_idx.zero_()
        self.logits_idx[:rows] = q[1:].long() - 1
        if kind == GRAPH_VERIFY:
            self.logits_idx[:size] = torch.arange(size, device=self.device)
        ms = self.mr.model_state
        if getattr(ms, "uses_ngram_embedding", False):
            ms.ngram_context.fill_(ms.ngram_eos_token_id)
        if self.spec_k:
            ms.num_accepted_tokens_gpu.fill_(1)

    def _kv_pool(self):
        """The KV pool as the engine's prompt cache copies it: one buffer of nblocks pages (a block id is a page holding
        all of its group's layers). Empty if the layers' caches are not all views of one such buffer."""
        kc = self.mr.kv_cache_config
        ctx = self.cfg.compilation_config.static_forward_context
        stride = kc.kv_cache_tensors[0].block_stride
        if any(t.block_stride != stride for t in kc.kv_cache_tensors):
            return {}
        stores = set()
        for grp in kc.kv_cache_groups:
            for ln in grp.layer_names:
                kv = ctx[ln].kv_cache
                while isinstance(kv, (list, tuple)):
                    kv = kv[0]
                st = kv.untyped_storage()
                stores.add((st.data_ptr(), st.nbytes()))
        if len(stores) != 1:
            return {}
        ptr, nbytes = stores.pop()
        if nbytes < self.num_blocks * stride or stride % 16:
            return {}
        return dict(kv_pool=ptr, kv_page_bytes=stride)

    def _zero_pages(self, n):
        """Zero blocks [0, n) of the shared KV pool (block 0: the null block every group's padding points at)."""
        kc = self.mr.kv_cache_config
        ctx = self.cfg.compilation_config.static_forward_context
        kv = ctx[kc.kv_cache_groups[0].layer_names[0]].kv_cache
        while isinstance(kv, (list, tuple)):
            kv = kv[0]
        raw = torch.empty(0, dtype=torch.uint8, device=self.device).set_(kv.untyped_storage())
        raw[:n * kc.kv_cache_tensors[0].block_stride].zero_()

    def dummy_rows(self, kind, size, rows):
        """Inputs for timing the graphs at boot (the scheduler's initial cost model; it refines each graph's cost
        from its measured replays). By default the dummy: padding tokens skip the MoE experts, so the initial costs are
        20-50% low for large steps. GCPU_REAL_TIMING=1: tokens not marked as padding, every row on block 1 (zeroed;
        unused before the engine starts) - closer for small steps, but some rows still produce NaN hidden states."""
        self.dummy(kind, size, rows)
        if not os.environ.get("GCPU_REAL_TIMING"):         # opt-in: the null-block rows still produce NaN hidden
            return                                          # states, which skews the experts' routing
        # every row on block 1 (zeroed; the engine hands out no block before it starts): rows on the null block skip
        # the recurrent kernels and leave their outputs unset, whose NaNs would route all tokens to the same experts
        self._zero_pages(2)
        for t in self.mr.block_tables.input_block_tables:
            t[:rows] = 1
        b = self.mr.input_buffers
        g = torch.Generator(device=self.device); g.manual_seed(1234 + size)
        b.input_ids[:size] = torch.randint(1000, 30000, (size,), generator=g, device=self.device, dtype=b.input_ids.dtype)
        b.is_padding[:size] = False

    # ---- MTP drafts -------------------------------------------------------------------------------------------
    def _setup_mtp(self, cfg):
        """vLLM loaded the MTP head as its speculator (one sparse-attention decoder layer that shares the target's
        attention cache groups). gcpu keeps the EAGLE-style draft state: replay j of a DRAFT(B) graph runs the head for
        B rows of one token and writes the j-th draft of every row."""
        mr = self.mr
        sp = getattr(mr, "speculator", None)
        if sp is None or not hasattr(sp, "model"):
            raise RuntimeError("MTP: vLLM did not load a speculator (needs speculative_config method mtp)")
        self.draft = sp.model
        kc = mr.kv_cache_config
        self.mtp_groups = sorted({g for g, grp in enumerate(kc.kv_cache_groups) if any(n.startswith("mtp.") for n in grp.layer_names)})
        if not self.mtp_groups or any(self.groups[g]["kind"] == "state" for g in self.mtp_groups):
            raise NotImplementedError(f"MTP head cache groups {self.mtp_groups}: expected attention groups only")
        hf = cfg.model_config.hf_text_config
        H, hc = cfg.model_config.get_hidden_size(), max(1, getattr(hf, "hc_count", 1))
        dt, dev, R, T = cfg.model_config.dtype, self.device, self.max_rows, self.max_tokens
        z = lambda *s, d=torch.int64: torch.zeros(*s, dtype=d, device=dev)
        self.d_ids, self.d_pos, self.d_lim, self.d_gidx = z(R), z(R), z(R), z(R)
        self.d_first, self.d_step = z(1), z(1)
        self.d_drafts = z(self.spec_k, R)
        self.d_hid = z(R, hc * H, d=dt)                 # the head's multi-stream output, carried between replays
        self.d_chid = z(T, hc * H, d=dt)                # the target's multi-stream hidden of each step token
        self.d_qsl = torch.arange(R + 1, dtype=torch.int32, device=dev)
        self.d_seq = z(R, d=torch.int32)
        self.d_sm = torch.full((len(self.groups), R), -1, dtype=torch.int64, device=dev)
        self.d_pad = torch.ones(R, dtype=torch.bool, device=dev)
        self.d_pos3 = z(3, R)
        self._dmeta = {}

    def _draft_argmax(self, hn):
        lm = self.draft.lm_head
        if self.tp == 1:
            return self.draft.compute_logits(hn)[:, :self.vocab].argmax(dim=-1)
        from vllm.distributed import tensor_model_parallel_all_reduce
        shard = lm.quant_method.apply(lm, hn, bias=None)   # whole logits on every rank: zero-padded shards summed
        per = lm.num_embeddings_per_partition
        full = torch.zeros(hn.shape[0], per * self.tp, dtype=shard.dtype, device=shard.device)
        full[:, self.rank * per:(self.rank + 1) * per] = shard
        return tensor_model_parallel_all_reduce(full)[:, :self.vocab].argmax(dim=-1)

    def _draft_step(self, B):
        """One replay: KV slots of the head's groups (positions below d_lim, else none), the head's metadata
        from the draft buffers, the head, greedy token; then the state moves on (input = this token, hidden = the
        head's multi-stream output, position + 1)."""
        from vllm.forward_context import BatchDescriptor, set_forward_context
        from vllm.config.compilation import CUDAGraphMode
        from vllm.v1.worker.gpu.attn_utils import build_attn_metadata, build_slot_mappings_by_layer
        mr, L = self.mr, self.max_model_len
        pos = self.d_pos[:B]
        ok = pos < self.d_lim[:B]
        for g in self.mtp_groups:
            d = self.groups[g]
            bt, bs = d["bt"][:B], d["block_size"]
            if d["kind"] == "paged":
                blk = torch.gather(bt, 1, torch.clamp(pos // bs, max=bt.shape[1] - 1).unsqueeze(1)).squeeze(1).long()
            else:                                         # circular buffer: the slot's one block
                blk = bt[:, 0].long()
            self.d_sm[g, :B] = torch.where(ok, blk * bs + pos % bs, torch.full_like(pos, -1))
        self.d_seq[:B] = (pos + 1).to(torch.int32)
        self.d_pad[:B] = ~ok
        groups = [grp if i in self.mtp_groups else [] for i, grp in enumerate(mr.attn_groups)]
        md = build_attn_metadata(attn_groups=groups, num_reqs=B, num_tokens=B, query_start_loc_gpu=self.d_qsl[:B + 1],
                                 query_start_loc_cpu=torch.arange(B + 1, dtype=torch.int32), max_query_len=1,
                                 seq_lens=self.d_seq, max_seq_len=L,
                                 block_tables=[t[:B] for t in mr.block_tables.input_block_tables],
                                 slot_mappings=self.d_sm[:, :B], kv_cache_config=mr.kv_cache_config,
                                 seq_lens_cpu_upper_bound=torch.full((B,), L, dtype=torch.int32),
                                 positions=pos, is_prefilling=torch.zeros(B, dtype=torch.bool))
        positions = pos
        if mr.model_state.rope_state is not None:
            self.d_pos3[:, :B].copy_(pos.unsqueeze(0).expand(3, B))
            positions = self.d_pos3[:, :B]
        hin = torch.where(self.d_first.view(1, 1) > 0, self.d_chid[self.d_gidx[:B]], self.d_hid[:B])
        with set_forward_context(md, self.cfg, num_tokens=B, cudagraph_runtime_mode=CUDAGraphMode.NONE,
                                 batch_descriptor=BatchDescriptor(num_tokens=B),
                                 slot_mapping=build_slot_mappings_by_layer(self.d_sm[:, :B], mr.kv_cache_config),
                                 is_padding=self.d_pad[:B]):
            out = self.draft(input_ids=self.d_ids[:B], positions=positions, hidden_states=hin)
        hn, hmulti = out if isinstance(out, tuple) else (out, out)
        tok = self._draft_argmax(hn)
        self.d_drafts[:, :B].index_copy_(0, self.d_step % self.spec_k, tok.unsqueeze(0))
        self.d_ids[:B].copy_(tok); self.d_hid[:B].copy_(hmulti)
        self.d_pos[:B].add_(1); self.d_step.add_(1); self.d_first.zero_()

    @torch.inference_mode()
    def capture(self, kind, size, rows):
        assert kind in GRAPH_KINDS and rows <= self.max_rows and size <= self.max_tokens
        assert (kind == GRAPH_DECODE and rows == size) or (kind != GRAPH_DECODE and size % rows == 0)
        assert kind != GRAPH_VERIFY or (self.spec_k and size // rows <= 1 + self.spec_k and size <= self.max_logits)
        if kind == GRAPH_DRAFT:
            assert self.mtp and rows == size
            self.d_ids.zero_(); self.d_pos.zero_(); self.d_lim.zero_(); self.d_gidx.zero_(); self.d_first.fill_(1)
            self.d_step.zero_()
            return capture_raw(lambda: self._draft_step(size), self.stream, self.pool, self._keep)
        self._ib[(kind, size, rows)] = self._input_batch(kind, size, rows)
        self.dummy(kind, size, rows)
        return capture_raw(lambda: self._step(kind, size, rows), self.stream, self.pool, self._keep)

    def _lm(self):
        """(lm_head, logits_processor) of the text model (multimodal wrappers keep them in language_model)."""
        m = self.mr.model
        m = m if hasattr(m, "lm_head") else m.language_model
        return m.lm_head, m.logits_processor

    # ---- tensor parallel ------------------------------------------------------------------------------------------
    def _setup_tp(self, cfg):
        """Every collective inside gcpu's graphs must be vLLM's custom all-reduce (NVLink, no NCCL in the loop):
        raise its max_size above the largest step's activations; logits stay sharded (gcpu merges the ranks)."""
        from vllm.distributed.device_communicators.custom_all_reduce import CustomAllreduce
        from vllm.distributed.parallel_state import get_tp_group
        lm, lp = self._lm()
        if getattr(lp, "soft_cap", None) is not None or getattr(lp, "scale", 1.0) != 1.0 or getattr(lm, "bias", None) is not None:
            raise NotImplementedError("tensor parallel logits: soft cap, scale or lm_head bias not supported yet")
        self._vper = lm.num_embeddings_per_partition
        hf = cfg.model_config.hf_text_config
        esize = torch.tensor([], dtype=cfg.model_config.dtype).element_size()
        need = self.max_tokens * cfg.model_config.get_hidden_size() * max(1, getattr(hf, "hc_count", 1)) * esize
        need = (need + (1 << 20)) // (1 << 20) * (1 << 20)
        g = get_tp_group()
        dc = g.device_communicator
        if dc.ca_comm is None or dc.ca_comm.disabled or dc.ca_comm.max_size <= need:
            if dc.ca_comm is not None:
                dc.ca_comm.close()
            dc.ca_comm = CustomAllreduce(group=g.cpu_group, device=self.device, max_size=need + (1 << 20))
            if dc.ca_comm.disabled:
                raise RuntimeError("tensor parallel needs vLLM's custom all-reduce (NVLink peer access between the GPUs)")
        self.ca_max_bytes = dc.ca_comm.max_size
        # all-gathers (the MTP head's column-parallel input projections gather their outputs) as a sum of zero-padded
        # shards on the custom all-reduce: exact (one owner per element), and no NCCL inside gcpu's loop
        if not getattr(dc, "_gcpu_ag", False):
            ca, ws, rk = dc.ca_comm, g.world_size, g.rank_in_group

            def all_gather(input_, dim=-1, _orig=dc.all_gather):
                if not input_.is_floating_point():
                    return _orig(input_, dim)
                d = dim % input_.dim()
                shape = list(input_.shape); n = shape[d]; shape[d] = n * ws
                full = torch.zeros(shape, dtype=input_.dtype, device=input_.device)
                full.narrow(d, rk * n, n).copy_(input_)
                out = ca.custom_all_reduce(full)
                return out if out is not None else _orig(input_, dim)
            dc.all_gather = all_gather
            dc._gcpu_ag = True

    def capture_session(self):
        """Wrap all captures: the custom all-reduce registers the graphs' buffers with the other ranks when the
        session ends. NCCL collectives are refused while capturing (they would need the CPU-free loop to run NCCL)."""
        import contextlib
        if self.tp == 1:
            return contextlib.nullcontext()
        from vllm.distributed.parallel_state import get_tp_group
        dc = get_tp_group().device_communicator
        ca = dc.ca_comm

        @contextlib.contextmanager
        def session():
            pn = getattr(dc, "pynccl_comm", None)
            saved = {}
            if pn is not None:
                for name in ("all_reduce", "all_gather", "reduce_scatter", "broadcast", "send", "recv"):
                    if hasattr(pn, name):
                        saved[name] = getattr(pn, name)

                        def refuse(*a, _n=name, **k):
                            raise RuntimeError(f"NCCL {_n} inside an gcpu graph (custom all-reduce max_size "
                                               f"{ca.max_size} too small, or an unsupported dtype)")
                        setattr(pn, name, refuse)
            try:
                with ca.capture():
                    yield
            finally:
                for name, fn in saved.items():
                    setattr(pn, name, fn)
        return session()

    def broadcast(self, obj):
        import torch.distributed as dist
        lst = [obj]
        dist.broadcast_object_list(lst, src=0, group=self.cpu_group)
        return lst[0]

    def barrier(self):
        import torch.distributed as dist
        dist.barrier(group=self.cpu_group)

    # ---- the model ABI the engine writes --------------------------------------------------------------------------
    @property
    def abi(self):
        return self                                       # time_graphs() calls abi.dummy_rows(...)

    def buffers(self):
        b, ms = self.mr.input_buffers, self.mr.model_state
        ng = getattr(ms, "uses_ngram_embedding", False)
        G = len(self.groups)
        return dict(
            input_ids=b.input_ids.data_ptr(), positions=b.positions.data_ptr(),
            slot_mapping=self.SM[self.pg].data_ptr(), block_table=self.groups[self.pg]["bt"].data_ptr(),
            seq_lens=b.seq_lens.data_ptr(), logits_idx=self.logits_idx.data_ptr(), logits=self.logits.data_ptr(),
            query_start_loc=b.query_start_loc.data_ptr(),
            vocab=self.lg_width, logits_stride=self.lg_stride, vocab_offset=self.lg_off, vocab_total=self.vocab,
            max_logits=self.max_logits, mixed_nlog=0, max_tokens=self.max_tokens, max_rows=self.max_rows,
            nblocks=self.num_blocks, block_size=self.block_size, max_blocks_per_seq=self.max_blocks_per_seq,
            max_model_len=self.max_model_len, max_prompt=self.max_model_len - 1,
            hybrid=1, ids_i32=1, is_padding=b.is_padding.data_ptr(), sm_base=self.SM.data_ptr(), pg_sm_row=self.pg,
            nacc=ms.num_accepted_tokens_gpu.data_ptr() if self.spec_k else 0,
            fixed=[dict(bt=d["bt"].data_ptr(), width=d["width"], block_size=d["block_size"],
                        circular=int(d["kind"] == "circular"), sm_row=d["g"], nblk=d["nblk"]) for d in self.fixed],
            ngram_ctx=ms.ngram_context.data_ptr() if ng else 0, ngram_n=ms.ngram_context_len if ng else 0,
            ngram_eos=ms.ngram_eos_token_id if ng else 0, ngram_stride=ms.ngram_context.shape[1] if ng else 0,
            n_groups=G, **self._kv_pool(),
            **(dict(d_ids=self.d_ids.data_ptr(), d_pos=self.d_pos.data_ptr(), d_lim=self.d_lim.data_ptr(),
                    d_gidx=self.d_gidx.data_ptr(), d_first=self.d_first.data_ptr(), d_step=self.d_step.data_ptr(),
                    d_drafts=self.d_drafts.data_ptr(), d_rows=self.max_rows, d_k=self.spec_k) if self.mtp else {}))
