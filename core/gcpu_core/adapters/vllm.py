"""vLLM adapter: vLLM's model code, kernels, KV-cache layout and attention-metadata builders, driven by gcpu.

Boot-time only. The adapter
  * builds a VllmConfig and loads the model with vLLM's loader (every architecture and quantization vLLM
    supports), with torch.compile on and vLLM's own CUDA graphs off: gcpu captures the graphs;
  * allocates the KV cache in the attention backend's own layout with vLLM's helpers; gcpu hands out the
    block ids (block 0 is the trash block, as vLLM's null block);
  * builds each graph's attention metadata once with vLLM's metadata builder, from tensors that are views of
    gcpu's model-ABI buffers, and refuses a backend whose metadata references anything else (that would be
    per-step host state the GPU scheduler cannot rewrite);
  * captures one graph per decode bucket and per mixed token budget and hands the raw cudaGraph_t over.

Tensor parallel (tp > 1): one adapter per GPU process, rank r on cuda:r, all ranks loading, capturing and timing
the same graphs in the same order. Every collective in the graphs is vLLM's custom all-reduce (NVLink peer
memory, no NCCL and no host proxy at run time): its size limit is raised to the largest step. The logits are
not gathered at all: each rank keeps its vocabulary shard and samples it (gcpu merges the ranks' best tokens).

Only vLLM's public-ish Python building blocks are used (EngineArgs, model loader, forward context, attention
metadata builders, the v2 model runner's KV helpers); no engine/scheduler/process machinery of vLLM runs.
"""
import dataclasses
import os

import torch

from ..engine import GRAPH_DECODE, GRAPH_DRAFT, GRAPH_MIXED, GRAPH_VERIFY
from .common import ABIBuffers, capture_raw

# Tensors a metadata object may carry that are not inputs: kernel scratch owned by the builder.
_SCRATCH_FIELDS = {"softmax_segm_output", "softmax_segm_max", "softmax_segm_expsum"}


def _dist_init_method():
    """A rendezvous that cannot collide with other processes (a TCP port picked here can be taken by another
    process before torch binds it): a fresh file, single rank."""
    import tempfile
    fd, path = tempfile.mkstemp(prefix="gcpu_dist_")
    os.close(fd)
    os.unlink(path)
    return f"file://{path}"


class VLLMAdapter:
    name = "vllm"

    def __init__(self, model_path, dtype="bfloat16", max_model_len=2048, block_size=16, nslots=32,
                 max_rows=32, max_tokens=2048, kv_tokens=None, compile=True, tp=1, rank=0, dist_init=None,
                 max_logits=None, draft=None, draft_k=0, mixed_nlog=0, attention_backend=None, custom_ops=None,
                 **engine_kwargs):
        assert max_model_len % block_size == 0
        self.model_path, self.dtype_name = model_path, dtype
        self.max_model_len, self.block_size = max_model_len, block_size
        self.max_blocks_per_seq = max_model_len // block_size
        self.nslots, self.max_rows, self.max_tokens = nslots, max_rows, max(max_tokens, max_rows)
        kv_tokens = kv_tokens or nslots * max_model_len
        self.nblocks = -(-kv_tokens // block_size) + 1             # +1: block 0 is the trash / null block
        self.mixed_rows = max_rows
        self.compile, self.engine_kwargs = compile, engine_kwargs
        self.tp, self.rank, self.dist_init = tp, rank, dist_init
        self.max_logits = max(max_logits or self.max_rows, self.max_rows)
        self.draft_path, self.draft_k, self.draft = draft, draft_k, None   # EAGLE-3 speculation
        self.mixed_nlog = mixed_nlog            # >0: MIXED graphs give this many logits rows (decode rows with drafts)
        self.attention_backend, self.custom_ops = attention_backend, custom_ops
        self._keep, self._meta = [], {}

    # ---- load ---------------------------------------------------------------------------------------
    @torch.inference_mode()
    def load(self):
        from vllm.config import set_current_vllm_config
        from vllm.engine.arg_utils import EngineArgs
        from vllm.model_executor.model_loader import get_model_loader
        from vllm.v1.core.kv_cache_utils import get_kv_cache_configs
        from vllm.v1.worker.gpu.attn_utils import get_kv_cache_spec, init_attn_backend, init_kv_cache
        from vllm.v1.worker.gpu_worker import init_worker_distributed_environment
        from vllm.v1.worker.workspace import init_workspace_manager

        kw = dict(model=self.model_path, dtype=self.dtype_name, max_model_len=self.max_model_len,
                  block_size=self.block_size, max_num_seqs=self.max_rows, max_num_batched_tokens=self.max_tokens,
                  enable_prefix_caching=False, disable_hybrid_kv_cache_manager=True, seed=0,
                  enforce_eager=not self.compile,
                  compilation_config=dict({"cudagraph_mode": "NONE"}, **({"custom_ops": self.custom_ops} if self.custom_ops else {}))
                  if self.compile else None)
        if self.attention_backend:
            kw["attention_backend"] = self.attention_backend
        if self.tp > 1:
            kw["tensor_parallel_size"] = self.tp
        if self.draft_path:
            kw["speculative_config"] = {"method": "eagle3", "model": self.draft_path,
                                        "num_speculative_tokens": self.draft_k}
        if os.environ.get("VLLM_BATCH_INVARIANT") == "1":   # batch-invariant mode needs an explicit backend
            kw["attention_backend"] = "FLASH_ATTN" if self.dtype_name in ("bfloat16", "float16") else "TRITON_ATTN"
        kw.update(self.engine_kwargs)
        self.cfg = cfg = EngineArgs(**{k: v for k, v in kw.items() if v is not None}).create_engine_config()
        cfg.cache_config.num_gpu_blocks_override = self.nblocks
        # vLLM keys its compile cache by this rank (torch_compile_cache/<hash>/rank_<r>_<dp>): compiled code is
        # specific to the rank's device, so each rank must have its own entry
        cfg.parallel_config.rank = self.rank
        dev = self.device = torch.device("cuda", self.rank)
        torch.cuda.set_device(dev)
        init_workspace_manager(dev)                                # scratch used by e.g. the fused-MoE kernels
        with set_current_vllm_config(cfg):
            init_worker_distributed_environment(cfg, rank=self.rank, local_rank=self.rank,
                                                distributed_init_method=self.dist_init or _dist_init_method())
            self.model = get_model_loader(cfg.load_config).load_model(vllm_config=cfg, model_config=cfg.model_config)
            if self.tp > 1:
                self._setup_tp(cfg, dev)
            if self.draft_path:
                self._load_draft(cfg)                              # before the KV spec: its layer needs KV too
            cfg.cache_config.kv_cache_layout = "HND"  # LOCAL PATCH: vllm 0.32 pypi wheel leaves layout unresolved
            spec = get_kv_cache_spec(cfg)
            per_block = sum(s.page_size_bytes for s in spec.values())
            self.kv_config = get_kv_cache_configs(cfg, [spec], [per_block * self.nblocks])[0]
            groups = self.kv_config.kv_cache_groups
            if len(groups) != 1:
                raise NotImplementedError(f"{len(groups)} KV-cache groups (hybrid model); gcpu needs one")
            if groups[0].kv_cache_spec.block_size != self.block_size or self.kv_config.num_blocks != self.nblocks:
                raise RuntimeError(f"vLLM chose block_size {groups[0].kv_cache_spec.block_size}, "
                                   f"{self.kv_config.num_blocks} blocks; gcpu expects {self.block_size}, {self.nblocks}")
            self.attn_backends, self.attn_groups = init_attn_backend(self.kv_config, cfg, dev)
            self.kv_caches = []
            init_kv_cache(self.kv_caches, cfg.compilation_config.static_forward_context, self.kv_config,
                          self.attn_backends, dev, cfg.cache_config.cache_dtype)
        self.kv_bytes = sum(t.numel() * t.element_size() for t in {id(t): t for t in self.kv_caches}.values())
        self.backend = sorted({b.get_name() for b in self.attn_backends.values()})
        self.vocab = cfg.model_config.get_vocab_size()
        if self.tp == 1:                                           # logits columns this rank holds and samples
            self.lg_off, self.lg_width, self.lg_stride = 0, self.vocab, self.vocab
        else:
            self.lg_off = self.rank * self._vper
            self.lg_width, self.lg_stride = max(0, min(self._vper, self.vocab - self.lg_off)), self._vper
        self.abi = ABIBuffers(self.max_tokens, self.max_rows, self.max_blocks_per_seq, self.lg_stride, dev, self.max_logits)
        if self.draft is not None:
            self.abi.add_draft(self.max_rows, self.draft_k, cfg.model_config.get_hidden_size(), cfg.model_config.dtype)
        self.stream = torch.cuda.Stream()
        self.pool = torch.cuda.graph_pool_handle()
        # First call compiles. Trace at the full token budget (as vLLM's own warm-up does): a first trace at
        # one token would specialize the token dimension to 1 and break every other graph size.
        key = (GRAPH_MIXED, self.max_tokens, min(self.max_rows, self.max_tokens))
        self.abi.dummy(*key)
        with set_current_vllm_config(cfg):
            self._meta[key] = self._metadata(*key)
            self._step(*key)
        torch.cuda.synchronize()


    # ---- EAGLE-3 ------------------------------------------------------------------------------------
    def _load_draft(self, cfg):
        """The draft head (vLLM's Eagle3 model, TP-sharded like the target) and the target's auxiliary hidden
        states it reads (three layers, from the draft's config or the model's defaults)."""
        from vllm.compilation.backends import set_model_tag
        from vllm.model_executor.model_loader import get_model
        sc = cfg.speculative_config
        layers = getattr(sc.draft_model_config.hf_config, "eagle_aux_hidden_state_layer_ids", None)
        self.aux_layers = tuple(layers) if layers else self.model.get_eagle3_default_aux_hidden_state_layers()
        self.model.set_aux_hidden_state_layers(self.aux_layers)
        with set_model_tag("eagle_head"):
            self.draft = get_model(vllm_config=cfg, model_config=sc.draft_model_config, load_config=sc.draft_load_config)
        d2t = getattr(self.draft, "draft_id_to_target_id", None)
        self.d2t = d2t.data if d2t is not None else None
        lm = self.draft.lm_head
        self._dvper = lm.num_embeddings_per_partition
        self.draft_vocab = getattr(self.draft.config, "draft_vocab_size", None) or self.draft.config.vocab_size

    def _draft_argmax(self, hn):
        """Greedy draft tokens (target ids) from the draft's normed hidden states. With tp > 1 the draft logits are
        made whole on every rank by a sum of zero-padded shards over the custom all-reduce, so every rank picks
        the same tokens without exchanging them."""
        lm = self.draft.lm_head
        shard = lm.quant_method.apply(lm, hn, bias=None)
        if self.tp > 1:
            from vllm.distributed import tensor_model_parallel_all_reduce
            full = torch.zeros(hn.shape[0], self._dvper * self.tp, dtype=shard.dtype, device=shard.device)
            full[:, self.rank * self._dvper:(self.rank + 1) * self._dvper] = shard
            shard = tensor_model_parallel_all_reduce(full)
        a = shard[:, :self.draft_vocab].argmax(dim=-1)
        return a + self.d2t[a] if self.d2t is not None else a

    def _draft_step(self, B):
        """One replay of the draft for B rows (one token each): KV slot, draft layer, greedy token; then the state
        moves on (input = this token, hidden = the draft's pre-norm output, position + 1)."""
        from vllm.config import CUDAGraphMode
        from vllm.forward_context import BatchDescriptor, set_forward_context
        b, BS, MB = self.abi, self.block_size, self.max_blocks_per_seq
        md, slots = self._meta[(GRAPH_DRAFT, B, B)]
        pos = b.d_pos[:B]
        blk = torch.gather(b.block_table[:B], 1, torch.clamp(pos // BS, max=MB - 1).unsqueeze(1)).squeeze(1).long()
        b.d_slot[:B].copy_(torch.where(pos < b.d_lim[:B], blk * BS + pos % BS, pos % BS))   # else: trash block 0
        b.d_seq[:B].copy_(pos + 1)
        hin = torch.where(b.d_first.view(1, 1) > 0, b.d_chid[b.d_gidx[:B]], b.d_hid[:B])
        with set_forward_context(md, self.cfg, num_tokens=B, cudagraph_runtime_mode=CUDAGraphMode.NONE,
                                 batch_descriptor=BatchDescriptor(num_tokens=B), slot_mapping=slots):
            hn, hpre = self.draft(input_ids=b.d_ids[:B], positions=pos, hidden_states=hin)
        tok = self._draft_argmax(hn)
        b.d_drafts[:, :B].index_copy_(0, b.d_step % self.draft_k, tok.unsqueeze(0))
        b.d_ids[:B].copy_(tok); b.d_hid[:B].copy_(hpre)
        b.d_pos[:B].add_(1); b.d_step.add_(1); b.d_first.zero_()

    # ---- tensor parallel ----------------------------------------------------------------------------
    def _setup_tp(self, cfg, dev):
        from vllm.distributed.device_communicators.custom_all_reduce import CustomAllreduce
        from vllm.distributed.parallel_state import get_tp_group
        lm, lp = self.model.lm_head, self.model.logits_processor
        if getattr(lp, "soft_cap", None) is not None or getattr(lp, "scale", 1.0) != 1.0 or getattr(lm, "bias", None) is not None:
            raise NotImplementedError("tensor parallel logits: soft cap, scale or lm_head bias not supported yet")
        self._vper = lm.num_embeddings_per_partition                # this rank's (padded) vocabulary shard
        esize = torch.tensor([], dtype=cfg.model_config.dtype).element_size()
        need = self.max_tokens * cfg.model_config.get_hidden_size() * esize
        need = (need + (1 << 20)) // (1 << 20) * (1 << 20)          # strictly below max_size, in MiB
        g = get_tp_group()
        dc = g.device_communicator
        # Every collective of every step must take the custom path. vLLM turns it off in batch-invariant mode (it
        # uses a deterministic NCCL tree there); at tp = 2 both compute x0 + x1 rounded once, so gcpu keeps it.
        if dc.ca_comm is None or dc.ca_comm.disabled or dc.ca_comm.max_size <= need:
            if dc.ca_comm is not None:
                dc.ca_comm.close()
            dc.ca_comm = CustomAllreduce(group=g.cpu_group, device=dev, max_size=need + (1 << 20))
            if dc.ca_comm.disabled:
                raise RuntimeError("tensor parallel needs vLLM's custom all-reduce (NVLink peer access between the GPUs)")
        self.ca_max_bytes = dc.ca_comm.max_size
        self.cpu_group = g.cpu_group

    def capture_session(self):
        """Wrap all captures: vLLM's custom all-reduce records the buffers the graphs use and registers them with
        the other ranks (CUDA IPC) when the session ends."""
        import contextlib
        if self.tp == 1:
            return contextlib.nullcontext()
        from vllm.distributed.parallel_state import get_tp_group
        return get_tp_group().device_communicator.ca_comm.capture()

    def broadcast(self, obj):
        """Rank 0's obj to every rank (boot time, over the CPU process group)."""
        import torch.distributed as dist
        lst = [obj]
        dist.broadcast_object_list(lst, src=0, group=self.cpu_group)
        return lst[0]

    def barrier(self):
        import torch.distributed as dist
        dist.barrier(group=self.cpu_group)

    def _logits(self, hs):
        """[rows, lg_stride]: the full logits (tp = 1) or this rank's vocabulary shard (no collective)."""
        if self.tp == 1:
            return self.model.compute_logits(hs)[:, :self.vocab]
        lm = self.model.lm_head
        return lm.quant_method.apply(lm, hs, bias=None)

    # ---- attention metadata: built once per graph, inputs are views of the ABI buffers ----------------
    def _metadata(self, kind, size, rows):
        from vllm.v1.worker.gpu.attn_utils import build_attn_metadata, build_slot_mappings_by_layer
        b = self.abi
        if kind == GRAPH_DRAFT:                                    # B rows of one token, the draft's own state
            md = build_attn_metadata(attn_groups=self.attn_groups, num_reqs=rows, num_tokens=size,
                                     query_start_loc_gpu=b.d_qsl[:rows + 1],
                                     query_start_loc_cpu=torch.arange(rows + 1, dtype=torch.int32),
                                     max_query_len=1, seq_lens=b.d_seq, max_seq_len=self.max_model_len,
                                     block_tables=[b.block_table[:rows]], slot_mappings=b.d_slot[:size].unsqueeze(0),
                                     kv_cache_config=self.kv_config)
            self._check_passthrough(md)
            return md, build_slot_mappings_by_layer(b.d_slot[:size].unsqueeze(0), self.kv_config)
        qsl_cpu = (torch.arange(rows + 1, dtype=torch.int32) if kind == GRAPH_DECODE
                   else torch.tensor([0] + [size] * rows, dtype=torch.int32))   # MIXED and VERIFY: varlen rows
        slot = b.slot_mapping[:size].unsqueeze(0)                  # [kv groups = 1, tokens]
        md = build_attn_metadata(attn_groups=self.attn_groups, num_reqs=rows, num_tokens=size,
                                 query_start_loc_gpu=b.query_start_loc[:rows + 1], query_start_loc_cpu=qsl_cpu,
                                 max_query_len=1 if kind == GRAPH_DECODE else size, seq_lens=b.seq_lens,
                                 max_seq_len=self.max_model_len, block_tables=[b.block_table[:rows]],
                                 slot_mappings=slot, kv_cache_config=self.kv_config)
        self._check_passthrough(md)
        return md, build_slot_mappings_by_layer(slot, self.kv_config)

    def _check_passthrough(self, md):
        ours = {t.untyped_storage().data_ptr() for t in self.abi.all()}
        for m in {id(m): m for m in md.values()}.values():
            fields = dataclasses.fields(m) if dataclasses.is_dataclass(m) else []
            for f in fields:
                v = getattr(m, f.name)
                if isinstance(v, torch.Tensor) and v.untyped_storage().data_ptr() not in ours and f.name not in _SCRATCH_FIELDS:
                    raise NotImplementedError(
                        f"{type(m).__name__}.{f.name} is not a view of gcpu's buffers: this attention backend "
                        f"needs per-step host work and cannot run GPU-resident yet")

    # ---- one model step (what gets captured) ------------------------------------------------------
    def _step(self, kind, size, rows):
        from vllm.config import CUDAGraphMode
        from vllm.forward_context import BatchDescriptor, set_forward_context
        b = self.abi
        md, slots = self._meta[(kind, size, rows)]
        if kind == GRAPH_DRAFT:
            return self._draft_step(size)
        with set_forward_context(md, self.cfg, num_tokens=size, cudagraph_runtime_mode=CUDAGraphMode.NONE,
                                 batch_descriptor=BatchDescriptor(num_tokens=size), slot_mapping=slots):
            h = self.model(input_ids=b.input_ids[:size], positions=b.positions[:size])
            if self.draft is not None:
                # EAGLE-3 catch-up: the draft's KV for every token of the step, from the target's hidden states and
                # the next token in the row (a row's last token gets its real next token in the first draft replay)
                h, aux = h
                chid = self.draft.combine_hidden_states(torch.cat(aux, dim=-1))
                b.d_chid[:size].copy_(chid)
                self.draft(input_ids=torch.roll(b.input_ids[:size], -1), positions=b.positions[:size], hidden_states=chid)
        nlog = size if kind == GRAPH_VERIFY else self.mixed_nlog if kind == GRAPH_MIXED and self.mixed_nlog else rows
        b.logits[:nlog].copy_(self._logits(h[b.logits_idx[:nlog]]))

    @torch.inference_mode()
    def capture(self, kind, size, rows):
        from vllm.config import set_current_vllm_config
        assert rows <= self.max_rows and size <= self.max_tokens and (kind != GRAPH_DECODE or rows == size)
        assert kind != GRAPH_VERIFY or (rows <= size and size <= self.max_logits)
        assert kind != GRAPH_DRAFT or (self.draft is not None and rows == size)
        self.abi.dummy(kind, size, rows)
        with set_current_vllm_config(self.cfg):
            self._meta[(kind, size, rows)] = self._metadata(kind, size, rows)
            return capture_raw(lambda: self._step(kind, size, rows), self.stream, self.pool, self._keep)

    def buffers(self):
        return dict(self.abi.pointers(), vocab=self.lg_width, logits_stride=self.lg_stride, vocab_offset=self.lg_off,
                    vocab_total=self.vocab, max_logits=self.max_logits, mixed_nlog=self.mixed_nlog,
                    max_tokens=self.max_tokens, max_rows=self.max_rows, nblocks=self.nblocks,
                    block_size=self.block_size, max_blocks_per_seq=self.max_blocks_per_seq,
                    max_model_len=self.max_model_len, max_prompt=self.max_model_len - 1)
