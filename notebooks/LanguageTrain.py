import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OBJC_DISABLE_INITIALIZE_FORK_SAFETY"] = "YES"  # allow fork()-based DataLoader workers after Metal init (macOS/MPS)
import torch
from torch.utils.data import Dataset, DataLoader
from torch.utils.checkpoint import checkpoint
import tiktoken
from torch import nn
from datasets import load_dataset
from tqdm import tqdm
import time
import torch.nn.functional as F
import math
import itertools
import argparse
import numpy as np
from contextlib import nullcontext
from torch.nn import GELU


MPS_MEMORY_CAP_GIB = 24.0  # hard cap for MPS allocator to avoid OOM hangs across epochs


def _apply_mps_memory_cap(cap_gib: float = MPS_MEMORY_CAP_GIB):
    """Cap the MPS allocator at `cap_gib` GiB. Raises a clean OOM instead of
    hanging in swap when training spills past the cap mid-epoch."""
    if not torch.backends.mps.is_available():
        return
    cap_bytes = int(cap_gib * (1024 ** 3))
    rec_max = None
    if hasattr(torch.mps, "recommended_max_memory"):
        try:
            rec_max = int(torch.mps.recommended_max_memory())
        except Exception:
            rec_max = None
    if rec_max and hasattr(torch.mps, "set_per_process_memory_fraction"):
        # fraction is relative to recommended_max_memory; clamp to API range [0, 2.0]
        fraction = max(0.0, min(2.0, cap_bytes / rec_max))
        torch.mps.set_per_process_memory_fraction(fraction)
        print(f"MPS memory cap: {cap_gib:.1f} GiB "
              f"(fraction={fraction:.3f} of recommended_max={rec_max/1024**3:.1f} GiB)")
    else:
        print(f"MPS memory cap requested ({cap_gib:.1f} GiB) but "
              f"torch.mps.set_per_process_memory_fraction is unavailable.")


def _amp_ctx(device):
    """Mixed-precision autocast for matmul-heavy forward. bfloat16 has wide
    dynamic range so we don't need a GradScaler (which has no MPS impl).
    MPS: disabled — F.cross_entropy upcasts to fp32, so the memory-bound
    softmax over a 50257-row vocab is unchanged while every matmul pays
    bf16 conversion overhead. Profiled slower; keep eager fp32 on MPS."""
    if device == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


RACE_MIN_CONTEXT = 50000  # RACE only pays off at long context; see profile_race_vs_softmax.py
                          # (RACE is 0.24x-0.86x softmax's fwd+bwd speed through T=2048 and
                          # only wins because softmax OOMs, at T>=4096+). Below this
                          # threshold softmax is both faster and lower-risk.


def _gate_attn_type(attn_type, context_length, threshold=RACE_MIN_CONTEXT):
    """Enforce: use RACE only for context_length >= threshold, softmax ('gpt')
    otherwise. Silently training RACE at short context pays its attention tax
    (measured ~3.5x slower at T=128) for none of its long-context benefit."""
    if attn_type == "race" and context_length < threshold:
        print(f"attn-type 'race' requested but context_length={context_length} < "
              f"{threshold}; falling back to 'gpt' (softmax) attention.")
        return "gpt"
    return attn_type


def pick_device():
    if torch.cuda.is_available():
        dev = "cuda"
    elif torch.backends.mps.is_available():
        dev = "mps"
        _apply_mps_memory_cap()
    else:
        dev = "cpu"
    print(f"Selected device: {dev}")
    return dev


# DataLoader worker count. NOTE: LanguageTrain's DatasetV1.__getitem__ is just a
# pair of tensor slices into one in-memory LongTensor (microseconds, no
# decode/augmentation), so workers add fork + per-worker RSS overhead for ~no
# throughput gain -- unlike ClassificationTask/VisionTask whose __getitem__ does
# real CPU work. Kept configurable via --num-workers (see main()); on macOS/MPS,
# workers>0 must use the 'fork' start method (DL_CTX) so the spawned processes
# can reconstruct this script-defined DatasetV1 and inherit the loaded tensor.
NUM_WORKERS = 4
DL_CTX      = None


def _set_worker_globals(num_workers: int):
    """Configure module-level DataLoader worker settings. With workers>0 on
    macOS, use the 'fork' context so workers inherit the tokenized tensor via
    copy-on-write instead of failing to pickle the script-defined Dataset."""
    global NUM_WORKERS, DL_CTX
    NUM_WORKERS = max(0, int(num_workers))
    if NUM_WORKERS > 0:
        import multiprocessing as _mp
        DL_CTX = _mp.get_context("fork")
    else:
        DL_CTX = None


# On MPS the [B·T, V] head+CE backward dominates the step (~50% at V=50257);
# a 16k BPE was profiled at 2.8x raw it/s (~2x wall-clock after the smaller
# vocab tokenizes the corpus into more pieces). Train the tokenizer file with
# `python tokenizer_train.py`. If missing, fall back to GPT-2 (V=50257, slow).
_TOKENIZER_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "tokenizer_wikitext_16384.json",
)


def _streaming_encode_factory(encode_str):
    """Return a function that turns an iterable of text lines into a 1-D
    int64 torch.LongTensor without ever materializing the full Python
    list-of-ids. Encodes ~`chunk_lines` lines at a time, dumps each chunk's
    ids into a numpy int64 array, then concatenates once at the end.

    WikiText-103 has ~100M tokens, so the naive `encode(full_corpus)` path
    holds a ~2.8 GB Python list (28 B per small int) co-existing with the
    LongTensor; on 16 GB hosts this drives the OS into swap before the
    DataLoader even forks its workers."""
    def encode_lines_to_tensor(lines_iter, chunk_lines=2000):
        pieces = []
        chunk = []
        def flush(buf):
            if not buf:
                return
            ids = encode_str("\n\n".join(buf))
            pieces.append(np.asarray(ids, dtype=np.int64))
            buf.clear()
        for s in lines_iter:
            if s and not s.isspace():
                chunk.append(s)
            if len(chunk) >= chunk_lines:
                flush(chunk)
        flush(chunk)
        if not pieces:
            return torch.empty(0, dtype=torch.long)
        arr = np.concatenate(pieces)
        pieces.clear()
        return torch.from_numpy(arr)  # int64 ↔ torch.long, shared storage
    return encode_lines_to_tensor


def _load_tokenizer():
    if os.path.exists(_TOKENIZER_PATH):
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(_TOKENIZER_PATH)
        v = tok.get_vocab_size()
        print(f"Tokenizer: {_TOKENIZER_PATH} (vocab={v})")
        encode_str = lambda text: tok.encode(text).ids
        decode_ids = lambda ids: tok.decode(ids)
        return encode_str, _streaming_encode_factory(encode_str), v, decode_ids
    enc = tiktoken.get_encoding("gpt2")
    print(f"Tokenizer: tiktoken gpt2 (vocab=50257). "
          f"`python tokenizer_train.py` for ~2x MPS speedup.")
    encode_str = lambda text: enc.encode(text, allowed_special={"<|endoftext|>"})
    decode_ids = lambda ids: enc.decode(ids)
    return encode_str, _streaming_encode_factory(encode_str), 50257, decode_ids


_ENCODE, _ENCODE_LINES, _VOCAB_SIZE, _DECODE = _load_tokenizer()


CONFIG = {
    "vocab_size": _VOCAB_SIZE,
    "context_length": 128, # Context length.
    "emb_dim": 384,         # Embedding dimension
    "n_heads": 6,          # Number of attention heads
    "n_layers": 6,         # Number of layers
    "drop_rate": 0.1,       # Dropout rate
    "qkv_bias": False,       # Query-Key-Value bias
    "K": 2,                  # Number of Hyperplanes
    "L": 2,                  # Number of Hash Functions
    "M": 1                  # Number of ensembles
}


class DatasetV1(Dataset):
    """Tokenizes the corpus once into a single contiguous LongTensor and
    returns sliding-window views in __getitem__. Avoids the original
    per-window tensor allocation and shrinks DataLoader IPC payload to a
    pair of slices (which fork workers share via copy-on-write)."""

    def __init__(self, token_ids, max_length, stride):
        if isinstance(token_ids, torch.Tensor):
            # Streaming-encode path already produced a LongTensor; reuse it
            # instead of allocating a second one.
            self.tokens = token_ids if token_ids.dtype == torch.long else token_ids.long()
        else:
            self.tokens = torch.tensor(token_ids, dtype=torch.long)
        self.max_length = max_length
        self.stride = stride

        # Match the original window count: i ∈ range(0, N - max_length, stride).
        N = self.tokens.numel()
        self.n_windows = max(0, (N - max_length - 1) // stride + 1) if N > max_length else 0

    def __len__(self):
        return self.n_windows

    def __getitem__(self, idx):
        start = idx * self.stride
        x = self.tokens[start : start + self.max_length]
        y = self.tokens[start + 1 : start + self.max_length + 1]
        return x, y


def _make_loader(token_ids, batch_size, max_length, stride,
                 shuffle=True, drop_last=True):
    """Build a DataLoader from already-tokenized ids (list or 1-D LongTensor).
    On macOS/MPS, spawned workers can't reconstruct this script-defined
    DatasetV1, so NUM_WORKERS>0 uses the 'fork' context (set at top)."""
    dataset = DatasetV1(token_ids, max_length, stride)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=NUM_WORKERS,
        multiprocessing_context=(DL_CTX if NUM_WORKERS else None),
        persistent_workers=(NUM_WORKERS > 0),
    )


def create_dataloader_v1(txt, batch_size, max_length,
                         stride, shuffle=True, drop_last=True):
    token_ids = _ENCODE(txt)
    loader = _make_loader(token_ids, batch_size, max_length, stride,
                          shuffle=shuffle, drop_last=drop_last)
    # Drop the Python list (~28 B/int → multi-GB on big corpora) now that
    # DatasetV1 has copied the ids into a LongTensor.
    del token_ids
    return loader



def load_ptb(context_len=CONFIG["context_length"], batch_size=16, stride=None):
    """
    Load PTB (Penn Treebank) and build train/val DataLoaders using GPT-2 BPE (tiktoken).
    Splits: train / validation / test. We use train and validation.
    """
    ds = load_dataset("ptb_text_only")  # HF dataset with PTB text-only splits

    # Prefer 'sentence' column, fallback to 'text' if needed
    def col_name(split):
        cols = ds[split].column_names
        return "sentence" if "sentence" in cols else "text"

    # Join non-empty lines into a single stream
    def join_lines(split):
        c = col_name(split)
        lines = [s for s in ds[split][c] if s and not s.isspace()]
        return "\n\n".join(lines).strip()

    train_text = join_lines("train")
    # Some mirrors use "validation", others "valid"—handle both:
    val_split = "validation" if "validation" in ds else ("valid" if "valid" in ds else "test")
    val_text   = join_lines(val_split)

    if stride is None:
        stride = context_len // 2
    print(f"PTB train chars: {len(train_text):,}")
    print(f"PTB val   chars: {len(val_text):,}")
    print(f"Token counts: {len(_ENCODE(train_text)):,} train, "
          f"{len(_ENCODE(val_text)):,} val  (vocab={_VOCAB_SIZE})")

    train_loader = create_dataloader_v1(
        train_text,
        batch_size=batch_size,
        max_length=context_len,
        stride=context_len//2,
        drop_last=True,
        shuffle=True,
    )
    val_loader = create_dataloader_v1(
        val_text,
        batch_size=batch_size,
        max_length=context_len,
        stride=context_len//2,
        drop_last=True,
        shuffle=True,
    )

    print(f"PTB train sequences: {len(train_loader.dataset):,}")
    print(f"PTB val   sequences: {len(val_loader.dataset):,}")
    return train_loader, val_loader


def load_wikitext(batch_size=16, config_name="wikitext-103-raw-v1"):
    # Stream-tokenize directly from Arrow rows. The previous path
    # (`ds[split]["text"]` → "\n\n".join(...) → _ENCODE(full_string)) co-held
    # a ~700 MB Python list of lines, a ~500 MB joined string, and a ~2.8 GB
    # Python list of ids -- ~4 GB peak before the LongTensor was even built.
    # Iterating the dataset and encoding in line-batches keeps peak at the
    # final tensor (~800 MB) plus a small per-chunk overhead.
    # config_name="wikitext-2-raw-v1" is the ~60x-smaller subset (same articles,
    # same 16k BPE) for fast attn-variant A/Bs -- minutes/epoch instead of hours.
    ds = load_dataset("wikitext", config_name)
    train_tokens = _ENCODE_LINES(ex["text"] for ex in ds["train"])
    val_tokens   = _ENCODE_LINES(ex["text"] for ex in ds["test"])
    del ds

    torch.manual_seed(123)
    ctx = CONFIG["context_length"]

    train_loader = _make_loader(
        train_tokens,
        batch_size=batch_size,
        max_length=ctx,
        stride=ctx,
        drop_last=True,
        shuffle=True,
    )
    val_loader = _make_loader(
        val_tokens,
        batch_size=batch_size,
        max_length=ctx,
        stride=ctx,
        drop_last=True,
        shuffle=True,
    )

    print(f"Train data size: {len(train_loader.dataset)}")
    print(f"Validation data size: {len(val_loader.dataset)}")

    return train_loader, val_loader


class LMModel(nn.Module):
    def __init__(self, cfg, attn_type="gpt", device="cpu"):
        """
        attn_type ∈ {"gpt","angular","race"}
        """
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb= nn.Dropout(cfg["drop_rate"])
        self.final_norm = nn.LayerNorm(cfg["emb_dim"])
        self.out_head   = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)
        # Weight tying: share the input-embedding matrix with the output projection.
        self.out_head.weight = self.tok_emb.weight

        # choose attention class
        if attn_type == "gpt":
            AttnBlock = TransformerBlock
        elif attn_type == "angular":
            AttnBlock = AngularBlock
        elif attn_type == "race":
            # our custom RACEBlock needs device
            AttnBlock = lambda c: RACEBlock(c, device)
        else:
            raise ValueError(attn_type)

        # build n_layers of whichever block
        self.blocks = nn.Sequential(
            *[AttnBlock(cfg) for _ in range(cfg["n_layers"])]
        )

        # GPT-2 / nanoGPT initialization. Default nn.Embedding is N(0,1)
        # (std=1); with weight tying that std=1 matrix is also the output
        # projection, so untouched it produces enormous initial logit
        # variance and slow early optimization. Re-init everything to std 0.02,
        # then give the residual *output* projections a 1/sqrt(2*n_layers)
        # shrink so the residual stream doesn't blow up with depth.
        self.apply(self._init_weights)
        for name, p in self.named_parameters():
            if (name.endswith("out_proj.weight")   # GPT / Angular attn proj
                    or name.endswith("att.o.weight")  # RACE attn proj
                    or name.endswith("ff.2.weight")): # FF down-projection
                torch.nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg["n_layers"]))

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward_hidden(self, x):
        """Embeddings + blocks + final norm, stopping short of the vocab
        projection -- lets callers project to vocab in chunks instead of
        materializing the full [B, T, vocab_size] logits at once."""
        B, T = x.shape
        pos = torch.arange(T, device=x.device).unsqueeze(0)
        x = self.tok_emb(x) + self.pos_emb(pos)
        x = self.drop_emb(x)
        if self.training:
            # Recompute each block's activations during backward instead of
            # keeping all n_layers of them live at once -- at long context
            # lengths the retained ACE prefix-sum tensors across every block
            # otherwise exceed the MPS memory cap.
            for block in self.blocks:
                x = checkpoint(block, x, use_reentrant=False)
        else:
            x = self.blocks(x)
        return self.final_norm(x)

    def forward(self, x):
        return self.out_head(self.forward_hidden(x))

# ----------------------------------- RACE Model ------------------------------------------

class BatchedACE(nn.Module):
    """
    Causal (LM) BatchedACE that optionally uses a single shared sketch
    or independent sketches per ensemble.
    Inputs:
      Khf, Vhf, Qhf : [M, B, T, H, d_k]
    """
    def __init__(self, d_k, K, L, M, device='cpu', share_planes: bool = True):
        super().__init__()
        self.d_k, self.K, self.L, self.M = d_k, K, L, M
        self.R = 1 << K
        self.share_planes = share_planes

        if share_planes:
            # Shared planes [L, K, d_k] --> [d_k, (L*K)]
            planes = torch.randn(L, K, d_k, device=device)
            self.register_buffer(
              'planes_T',
              planes.view(L*K, d_k).T
            )  # [d_k, L*K]
        else:
            # Independent planes [M, L, K, d_k] --> [M, d_k, (L*K)]
            planes = torch.randn(M, L, K, d_k, device=device)
            planes = planes.view(M, L*K, d_k).transpose(1,2)
            self.register_buffer('planes_T', planes)
            # planes_T: [M, d_k, L*K]

        # flatten protos [R, K] --> [K, R]
        corners = torch.tensor(
            list(itertools.product([-1., +1.], repeat=K)),
            device=device
        )
        self.register_buffer('protos_T', corners.T)  # [K, R]

        # # learnable temperature
        # self.logit_temp = nn.Parameter(torch.log(torch.tensor(1.0)))

    def forward(self, Khf, Vhf, Qhf):
        # [M, B, T, H, d_k]
        M, B, T, H, dk = Khf.shape
        assert M == self.M and dk == self.d_k
        scale = math.sqrt(dk)
        # scale = self.logit_temp.exp().clamp(1e-2, 10.0) # uncomment when you make scale learnable

        # collapse dims → [?, T, d_k]
        if self.share_planes:
            # full collapse over M·B·H
            N = M * B * H
            Kh2 = Khf.permute(0,1,3,2,4).contiguous().view(N, T, dk)
            Qh2 = Qhf.permute(0,1,3,2,4).contiguous().view(N, T, dk)
            V2  = Vhf.permute(0,1,3,2,4).contiguous().view(N, T, dk)

            # single GEMM per projection
            projK = Kh2 @ self.planes_T                # [N, T, L*K]
            projQ = Qh2 @ self.planes_T                # [N, T, L*K]
        else:
            # collapse only batch+head per ensemble: [M, BH, T, d_k]
            BH = B * H
            Kh2 = Khf.permute(0,1,3,2,4).contiguous().view(M, BH, T, dk)
            Qh2 = Qhf.permute(0,1,3,2,4).contiguous().view(M, BH, T, dk)
            V2  = Vhf.permute(0,1,3,2,4).contiguous().view(M, BH, T, dk)

            # one batched GEMM across ensembles
            projK = torch.einsum('mbtd, mds -> mbts', Kh2, self.planes_T)
            projQ = torch.einsum('mbtd, mds -> mbts', Qh2, self.planes_T)
            # merge M,BH → N
            projK = projK.contiguous().view(M*BH, T, self.L*self.K)
            projQ = projQ.contiguous().view(M*BH, T, self.L*self.K)
            V2    = V2.view(M*BH, T, dk)
            N     = M * BH

        # reshape --> [N, T, L, K]
        projK = projK.view(N, T, self.L, self.K)
        projQ = projQ.view(N, T, self.L, self.K)

        # soft‑hash & bucket‑protos
        logitsK = (projK.tanh().div(scale) @ self.protos_T)  # [N, T, L, R]
        probsK  = F.softmax(logitsK, dim=-1)
        logitsQ = (projQ.tanh().div(scale) @ self.protos_T)
        probsQ  = F.softmax(logitsQ, dim=-1)

        # 2) causal prefix sums
        A_pref = probsK.cumsum(dim=1)                                    # [N, T, L, R]
        B_pref = (probsK.unsqueeze(-1) * V2.unsqueeze(2).unsqueeze(3)).cumsum(dim=1)                                       # [N, T, L, R, d_k]
        E_pref = B_pref.div(A_pref.unsqueeze(-1).add(1e-6))              # [N, T, L, R, d_k]

        S      = self.L * self.R

        # 3) lookup via one batched bmm
        out2 = torch.bmm(
            probsQ.view(N*T, 1, S),            # [N*T, 1, S]
            E_pref.contiguous().view(N*T, S, dk)            # [N*T, S, d_k]
        ).view(N, T, dk)                       # --> [N, T, d_k]

        # 4) reshape back --> [M, B, T, H, d_k]
        out = out2.view(M, B, H, T, dk).permute(0,1,3,2,4)
        return out

class RACEAttention(nn.Module):
    """Multi‑head wrapper around BatchedACE."""
    def __init__(self, d, h, K, L, M, drop=0.1,
                 qkv_bias=False, device='cpu'):
        super().__init__()
        assert d % h == 0
        self.h, self.d_k, self.M = h, d//h, M
        self.q = nn.Linear(d, d, bias=qkv_bias)
        self.k = nn.Linear(d, d, bias=qkv_bias)
        self.v = nn.Linear(d, d, bias=qkv_bias)
        self.o = nn.Linear(d, d)
        self.drop = nn.Dropout(drop)
        self.ace = BatchedACE(
                       self.d_k, K, L, M, device=device
                   )

    def forward(self, x):
        B, T, _ = x.shape
        # split heads
        Q = self.q(x).view(B, T, self.h, self.d_k)
        K = self.k(x).view(B, T, self.h, self.d_k)
        V = self.v(x).view(B, T, self.h, self.d_k)
        # pack M ensembles
        pack = lambda z: z.unsqueeze(0).expand(self.M, -1, -1, -1, -1)
        Khf, Vhf, Qhf = pack(K), pack(V), pack(Q)
        # single-shot causal ACE
        out_h = self.ace(Khf, Vhf, Qhf)       # [M, B, T, H, d_k]
        # merge ensembles & heads: mean(0) already yields [B,T,H,d_k], the
        # right order to flatten heads per position -- no permute needed (a
        # prior version here added .permute(0,2,1,3) before the view, which
        # reads the flattened [B,H,T,d_k] buffer back out as [B,T,H*d_k]:
        # that scrambles heads across positions in a way that depends on the
        # *current* T, entangling different sequence lengths instead of
        # being causal per position -- see LanguageInfer.py's RACEAttention._merge).
        out   = out_h.mean(0).contiguous().view(B, T, -1)
        return self.drop(self.o(out))


class RACEBlock(nn.Module):
    def __init__(self, cfg, device='cpu'):
        super().__init__()
        self.att = RACEAttention(
                       d     = cfg["emb_dim"],
                       h     = cfg["n_heads"],
                       K     = cfg["K"],
                       L     = cfg["L"],
                       M     = cfg["M"],
                       drop  = cfg["drop_rate"],
                       qkv_bias    = cfg["qkv_bias"],
                       device      = device
                   )
        self.norm1 = nn.LayerNorm(cfg["emb_dim"])
        self.norm2 = nn.LayerNorm(cfg["emb_dim"])
        self.ff    = nn.Sequential(
                       nn.Linear(cfg["emb_dim"], 4*cfg["emb_dim"]),
                       nn.GELU(),
                       nn.Linear(4*cfg["emb_dim"], cfg["emb_dim"])
                   )
        self.drop  = nn.Dropout(cfg["drop_rate"])

    def forward(self, x):
        h = x
        x = self.norm1(x)
        x = self.att(x)
        x = self.drop(x) + h
        h = x
        x = self.norm2(x)
        x = self.ff(x)
        return self.drop(x) + h


# ----------------------------------- GPT Model ------------------------------------------
class MultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        assert (d_out % num_heads == 0), \
            "d_out must be divisible by num_heads"

        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads # Reduce the projection dim to match desired output dim

        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)  # Linear layer to combine head outputs
        self.dropout = nn.Dropout(dropout)
        self.register_buffer(
            "mask",
            torch.triu(torch.ones(context_length, context_length),
                       diagonal=1)
        )

    def forward(self, x):
        b, num_tokens, d_in = x.shape

        keys = self.W_key(x) # Shape: (b, num_tokens, d_out)
        queries = self.W_query(x)
        values = self.W_value(x)

        # We implicitly split the matrix by adding a `num_heads` dimension
        # Unroll last dim: (b, num_tokens, d_out) -> (b, num_tokens, num_heads, head_dim)
        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim)
        values = values.view(b, num_tokens, self.num_heads, self.head_dim)
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim)

        # Transpose: (b, num_tokens, num_heads, head_dim) -> (b, num_heads, num_tokens, head_dim)
        keys = keys.transpose(1, 2)
        queries = queries.transpose(1, 2)
        values = values.transpose(1, 2)

        # Compute scaled dot-product attention (aka self-attention) with a causal mask
        attn_scores = queries @ keys.transpose(2, 3)  # Dot product for each head

        # Original mask truncated to the number of tokens and converted to boolean
        mask_bool = self.mask.bool()[:num_tokens, :num_tokens]

        # Use the mask to fill attention scores
        attn_scores.masked_fill_(mask_bool, -torch.inf)

        attn_weights = torch.softmax(attn_scores / keys.shape[-1]**0.5, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Shape: (b, num_tokens, num_heads, head_dim)
        context_vec = (attn_weights @ values).transpose(1, 2)

        # Combine heads, where self.d_out = self.num_heads * self.head_dim
        context_vec = context_vec.contiguous().view(b, num_tokens, self.d_out)
        context_vec = self.out_proj(context_vec) # optional projection

        return context_vec

class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.att = MultiHeadAttention(
            d_in=cfg["emb_dim"],
            d_out=cfg["emb_dim"],
            context_length=cfg["context_length"],
            num_heads=cfg["n_heads"],
            dropout=cfg["drop_rate"],
            qkv_bias=cfg["qkv_bias"])
        self.ff = nn.Sequential(
            nn.Linear(cfg["emb_dim"], 4 * cfg["emb_dim"]), ## Expansion
            GELU(), ## Activation
            nn.Linear(4 * cfg["emb_dim"], cfg["emb_dim"]), ## Contraction
        )
        self.norm1 = nn.LayerNorm(cfg["emb_dim"])
        self.norm2 = nn.LayerNorm(cfg["emb_dim"])
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])

    def forward(self, x):
        # Shortcut connection for attention block
        shortcut = x
        x = self.norm1(x)
        x = self.att(x)  # Shape [batch_size, num_tokens, emb_size]
        x = self.drop_shortcut(x)
        x = x + shortcut  # Add the original input back

        # Shortcut connection for feed forward block
        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = self.drop_shortcut(x)
        x = x + shortcut  # Add the original input back

        return x

class GPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])

        self.trf_blocks = nn.Sequential(
            *[TransformerBlock(cfg) for _ in range(cfg["n_layers"])])

        self.final_norm = nn.LayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(
            cfg["emb_dim"], cfg["vocab_size"], bias=False
        )

    def forward(self, in_idx):
        _ , seq_len = in_idx.shape
        tok_embeds = self.tok_emb(in_idx)
        pos_embeds = self.pos_emb(torch.arange(seq_len, device=in_idx.device))
        x = tok_embeds + pos_embeds  # Shape [batch_size, num_tokens, emb_size]
        x = self.drop_emb(x)
        x = self.trf_blocks(x)
        x = self.final_norm(x)
        logits = self.out_head(x)
        return logits


# ----------------------------------- Angular Model ------------------------------------------

class AngularAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        assert (d_out % num_heads == 0), \
            "d_out must be divisible by num_heads"

        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads # Reduce the projection dim to match desired output dim

        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)  # Linear layer to combine head outputs
        self.dropout = nn.Dropout(dropout)

        self.register_buffer(
            "mask",
            torch.triu(torch.ones(context_length, context_length),
                       diagonal=1)
        )

    def forward(self, x, use_sketches=False):
        B, num_tokens, d_in = x.shape

        keys = self.W_key(x) # Shape: (b, num_tokens, d_out)
        queries = self.W_query(x)
        values = self.W_value(x)

        # We implicitly split the matrix by adding a `num_heads` dimension
        # Unroll last dim: (b, num_tokens, d_out) -> (b, num_tokens, num_heads, head_dim)
        keys = keys.view(B, num_tokens, self.num_heads, self.head_dim)
        values = values.view(B, num_tokens, self.num_heads, self.head_dim)
        queries = queries.view(B, num_tokens, self.num_heads, self.head_dim)

        # Transpose: (b, num_tokens, num_heads, head_dim) -> (b, num_heads, num_tokens, head_dim)
        keys = keys.transpose(1, 2)
        queries = queries.transpose(1, 2)
        values = values.transpose(1, 2)

        # Normalize for cosine similarity
        queries = F.normalize(queries, dim=-1, p=2, eps=1e-6)
        keys = F.normalize(keys, dim=-1, p=2, eps=1e-6)

        # Cosine similarity: [B, H, T_q, T_k]
        cos_sim = queries @ keys.transpose(2, 3)
        cos_sim = cos_sim.clamp(min=-0.999, max=0.999)
        attn_scores = 1 - torch.acos(cos_sim) / torch.pi
        # Original mask truncated to the number of tokens and converted to boolean
        mask_bool = self.mask.bool()[:num_tokens, :num_tokens]
        attn_scores.masked_fill_(mask_bool, 0.0)
        attn_weights = attn_scores.clamp(min=1e-6).pow(18.0)  # sharpen with γ
        attn_weights = attn_weights / (attn_weights.sum(dim=-1, keepdim=True) + 1e-6)

        attn_weights = self.dropout(attn_weights)
        if torch.isnan(attn_weights).any():
            with open("nan_log.txt", "a") as f:
                f.write("Null\n")
        context_vec = (attn_weights @ values)

        # Combine heads, where self.d_out = self.num_heads * self.head_dim
        context_vec = context_vec.transpose(1, 2).contiguous().view(B, num_tokens, self.d_out)
        context_vec = self.out_proj(context_vec) # optional projection

        return context_vec

class AngularBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.att = AngularAttention(
            d_in=cfg["emb_dim"],
            d_out=cfg["emb_dim"],
            context_length=cfg["context_length"],
            num_heads=cfg["n_heads"],
            dropout=cfg["drop_rate"],
            qkv_bias=cfg["qkv_bias"])
        self.ff = nn.Sequential(
            nn.Linear(cfg["emb_dim"], 4 * cfg["emb_dim"]), ## Expansion
            GELU(), ## Activation
            nn.Linear(4 * cfg["emb_dim"], cfg["emb_dim"]), ## Contraction
        )
        self.norm1 = nn.LayerNorm(cfg["emb_dim"])
        self.norm2 = nn.LayerNorm(cfg["emb_dim"])
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])

    def forward(self, x):
        # Shortcut connection for attention block
        shortcut = x
        x = self.norm1(x)
        x = self.att(x)  # Shape [batch_size, num_tokens, emb_size]
        x = self.drop_shortcut(x)
        x = x + shortcut  # Add the original input back

        # Shortcut connection for feed forward block
        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = self.drop_shortcut(x)
        x = x + shortcut  # Add the original input back

        return x

class AngularModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])

        self.trf_blocks = nn.Sequential(
            *[AngularBlock(cfg) for _ in range(cfg["n_layers"])])

        self.final_norm = nn.LayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(
            cfg["emb_dim"], cfg["vocab_size"], bias=False
        )

    def forward(self, in_idx):
        _ , seq_len = in_idx.shape
        tok_embeds = self.tok_emb(in_idx)
        pos_embeds = self.pos_emb(torch.arange(seq_len, device=in_idx.device))
        x = tok_embeds + pos_embeds  # Shape [batch_size, num_tokens, emb_size]
        x = self.drop_emb(x)
        x = self.trf_blocks(x)
        x = self.final_norm(x)
        logits = self.out_head(x)
        return logits


class LinearWarmupLR(torch.optim.lr_scheduler._LRScheduler):
    """
    Linear warmup to base LR for `warmup_steps` optimizer updates,
    then linear decay to 0 by `total_steps`. Step this *per optimizer step*.
    """
    def __init__(self, optimizer, warmup_steps, total_steps, last_epoch=-1):
        self.warmup_steps = max(1, int(warmup_steps))
        self.total_steps  = max(self.warmup_steps + 1, int(total_steps))
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        step = self.last_epoch + 1  # count optimizer steps
        lrs = []
        for base_lr in self.base_lrs:
            if step <= self.warmup_steps:
                lr = base_lr * (step / self.warmup_steps)
            else:
                progress = (step - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps)
                lr = base_lr * (1.0 - progress)
            lrs.append(lr)
        return lrs


def fast_clip_grad_norm_(params, max_norm):
    """
    Drop-in, numerically-identical replacement for
    torch.nn.utils.clip_grad_norm_ (2-norm). PyTorch's version takes a slow
    per-tensor path on MPS (no `foreach` kernels), costing ~35 ms/step here;
    this single accumulation loop is ~35x cheaper on MPS with the same result.
    """
    grads = [p.grad for p in params if p.grad is not None]
    if not grads:
        return torch.zeros((), device='cpu')
    total = torch.zeros((), device=grads[0].device)
    for g in grads:
        total = total + g.pow(2).sum()
    total_norm = total.sqrt()
    coef = (max_norm / (total_norm + 1e-6)).clamp(max=1.0)
    for g in grads:
        g.mul_(coef)
    return total_norm


def clean_state_dict(model):
    """state_dict with the torch.compile '_orig_mod.' prefix stripped, on CPU,
    so checkpoints reload into a plain (uncompiled) LMModel."""
    return {k.replace("_orig_mod.", ""): v.detach().cpu()
            for k, v in model.state_dict().items()}


# ----------------------------------- Diagnostics ------------------------------------------
# A tiny val-loss / perplexity here is NOT comparable to the WikiText benchmark
# numbers: those are word-level (or GPT-2-BPE), while this trains on a custom
# 16k sub-word BPE that chops text into many short, near-deterministic pieces
# (whitespace, ' = = ', '@-@', word-completions). That mechanically pushes
# per-token ppl far below the benchmark, independent of model quality. These
# helpers convert the metric to a tokenizer-independent form (bits-per-char,
# word-level ppl) and expose the teacher-forcing vs free-running gap.

def tokenizer_stats(tokens, decode, vocab_size, sample_cap=1_000_000):
    """Decode the val token stream once to measure how 'easy' the tokenization
    is. Returns (avg_chars_per_token, tokens_per_word, histogram_string)."""
    ids = tokens.tolist()
    if len(ids) > sample_cap:
        ids = ids[:sample_cap]
    text = decode(ids)
    n_tok = max(1, len(ids))
    n_wrd = max(1, len(text.split()))
    avg_chars = len(text) / n_tok
    toks_per_word = n_tok / n_wrd

    # frequency-weighted histogram of decoded per-token lengths
    freq = torch.bincount(torch.tensor(ids), minlength=vocab_size)
    present = (freq > 0).nonzero(as_tuple=True)[0].tolist()
    bins = {"1": 0, "2": 0, "3": 0, "4-5": 0, "6-8": 0, "9+": 0}
    for i in present:
        L, c = len(decode([i])), int(freq[i])
        if   L <= 1: bins["1"]   += c
        elif L == 2: bins["2"]   += c
        elif L == 3: bins["3"]   += c
        elif L <= 5: bins["4-5"] += c
        elif L <= 8: bins["6-8"] += c
        else:        bins["9+"]  += c
    total = max(1, sum(bins.values()))
    hist = ("Val token-length mix (by occurrence) -> "
            + "  ".join(f"{k}:{100 * v / total:4.1f}%" for k, v in bins.items()))
    return avg_chars, toks_per_word, hist


@torch.no_grad()
def _sample_continuation(model, prefix_ids, max_new_tokens, context_length,
                         device, temperature=0.8, top_k=40):
    """Free-running generation: feed the model its OWN samples back in, exactly
    like real inference -- unlike the teacher-forced val loss, which is handed
    the true history at every step."""
    model.eval()
    idx = prefix_ids.to(device)
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_length:]
        logits = model(idx_cond)[:, -1, :] / max(temperature, 1e-6)
        if top_k:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits = logits.masked_fill(logits < v[:, [-1]], float("-inf"))
        probs = torch.softmax(logits, dim=-1)
        nxt = torch.multinomial(probs, num_samples=1)
        idx = torch.cat([idx, nxt], dim=1)
    return idx[0].tolist()


def free_running_report(model, val_tokens, decode, device, ctx,
                        n=2, prefix_len=32, gen_len=48):
    """Real continuation vs the model's free-running continuation from the same
    held-out prefix -- makes the gap between low teacher-forced loss and actual
    autoregressive coherence visible."""
    N = val_tokens.numel()
    lines = ["Free-running samples (real vs model continuation):"]
    for k in range(n):
        start = max(0, min((k + 1) * (N // (n + 1)), N - prefix_len - gen_len - 1))
        prefix   = val_tokens[start:start + prefix_len].unsqueeze(0)
        gen_ids  = _sample_continuation(model, prefix, gen_len, ctx, device)
        real_ids = val_tokens[start:start + prefix_len + gen_len].tolist()
        lines.append(f"  [{k}] prefix: ...{decode(prefix[0].tolist())!r}")
        lines.append(f"      real  : {decode(real_ids[prefix_len:])!r}")
        lines.append(f"      model : {decode(gen_ids[prefix_len:])!r}")
    return "\n".join(lines)


def chunked_lm_loss(hidden, targets, out_head, chunk_size=4096, compute_acc=False):
    """Cross-entropy over the LM head, computed one token-chunk at a time.
    Each chunk's [chunk, vocab_size] logits (and cross_entropy's softmax
    buffers) are recomputed during backward via checkpointing and discarded
    before the next chunk -- at long context lengths the full
    [B*T, vocab_size] logits tensor is itself multiple GiB, on top of the
    similarly-sized softmax buffers cross_entropy needs, so materializing it
    in one shot (even under no_grad, e.g. validation) is the dominant memory
    cost. Under no_grad, h_chunk.requires_grad is False and the checkpoint
    call is skipped -- same chunking, no recompute overhead."""
    B, T, E = hidden.shape
    hidden = hidden.reshape(-1, E)
    targets = targets.reshape(-1)
    N = hidden.shape[0]
    total_loss = hidden.new_zeros(())
    total_correct = hidden.new_zeros(()) if compute_acc else None
    for start in range(0, N, chunk_size):
        end = min(start + chunk_size, N)
        h_chunk = hidden[start:end]
        y_chunk = targets[start:end]
        if h_chunk.requires_grad:
            logits_chunk = checkpoint(out_head, h_chunk, use_reentrant=False)
        else:
            logits_chunk = out_head(h_chunk)
        total_loss = total_loss + F.cross_entropy(
            logits_chunk, y_chunk, reduction="sum")
        if compute_acc:
            total_correct = total_correct + (logits_chunk.argmax(-1) == y_chunk).sum()
    mean_loss = total_loss / N
    if compute_acc:
        return mean_loss, total_correct / N
    return mean_loss


def train_model_simple(model, train_loader, val_loader, optimizer, device, num_epochs, cfg,
                       grad_accum_steps=1, attn_type="race", save_dir="checkpoints",
                       ce_chunk_size=4096):
    train_losses, val_losses, train_ppls, val_ppls = [], [], [], []
    train_accs, val_accs, train_times, val_times = [], [], [], []
    K, L, M = cfg.get("K", None), cfg.get("L", None), cfg.get("M", None)
    out_path = f"trial_K{K}_L{L}_M{M}_LM.txt"

    steps_per_epoch = len(train_loader)                          # micro-steps
    updates_per_epoch = math.ceil(steps_per_epoch / grad_accum_steps)  # optimizer steps
    total_updates  = num_epochs * updates_per_epoch
    warmup_updates = max(1, int(0.01 * total_updates))           # 1% warmup

    scheduler = LinearWarmupLR(
        optimizer,
        warmup_steps=warmup_updates,
        total_steps=total_updates,
    )

    def _log(fp, msg):
        print(msg); fp.write(msg + "\n"); fp.flush()

    best_val = float("inf")   # save the checkpoint with the lowest val loss
    best_path = None
    epochs_since_best = 0

    # Tokenizer-independent normalizers + token-length mix (computed once: the
    # tokenization doesn't change across epochs). Used to report bits-per-char
    # and word-level ppl alongside the (incomparable) sub-word ppl.
    val_tokens = getattr(val_loader.dataset, "tokens", None)
    if val_tokens is not None:
        avg_chars, toks_per_word, hist = tokenizer_stats(
            val_tokens, _DECODE, cfg["vocab_size"])
    else:
        avg_chars, toks_per_word, hist = float("nan"), float("nan"), ""
    ln2 = math.log(2)

    with open(out_path, "a", encoding="utf-8") as f:
        _log(f, f"Epochs: {num_epochs}")
        if hist:
            _log(f, hist)
            _log(f, f"Val tokenizer: {avg_chars:.2f} chars/tok, "
                    f"{toks_per_word:.2f} tok/word  (sub-word ppl is NOT "
                    f"comparable to word-level WikiText benchmarks)")
        _log(f, "-" * 72)
        global_update = 0

        for epoch in range(1, num_epochs + 1):
            # === TRAIN ===
            t0 = time.time()
            model.train()
            # Accumulate loss on-device; sync to host once per epoch (avoids a
            # GPU->CPU stall on every step from .item()). Train accuracy is
            # skipped here -- argmax over vocab_size is the single most
            # expensive op per step on MPS. Val accuracy still reported.
            total_loss = torch.zeros((), device=device)
            optimizer.zero_grad(set_to_none=True)
            accum_count = 0

            for x, y in tqdm(train_loader, desc=f"Epoch {epoch}"):
                x, y = x.to(device), y.to(device)
                with _amp_ctx(device):
                    hidden = model.forward_hidden(x)
                    loss = chunked_lm_loss(hidden, y, model.out_head, chunk_size=ce_chunk_size)

                # scale for accumulation
                (loss / grad_accum_steps).backward()
                accum_count += 1

                # metrics (unscaled), kept on-device
                total_loss += loss.detach()

                if accum_count == grad_accum_steps:
                    fast_clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                    scheduler.step()            # step scheduler *per optimizer step*
                    optimizer.zero_grad(set_to_none=True)
                    accum_count = 0
                    global_update += 1

            # flush remainder if last batch didn't hit the boundary
            if accum_count > 0:
                fast_clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_update += 1

            train_time = time.time() - t0
            train_times.append(train_time)
            tr_l = (total_loss / len(train_loader)).item()
            tr_a = float("nan")  # train accuracy intentionally not computed
            tr_p = math.exp(tr_l)

            # Release cached MPS blocks before validation so the allocator
            # starts the eval phase with a clean slate (prevents OOM in ep 2+).
            if device == "mps" and hasattr(torch.mps, "empty_cache"):
                torch.mps.empty_cache()

            # === VALIDATION ===
            t1 = time.time()
            model.eval()
            val_loss_total = torch.zeros((), device=device)
            val_acc_total  = torch.zeros((), device=device)
            with torch.no_grad(), _amp_ctx(device):
                for x, y in val_loader:
                    x, y = x.to(device), y.to(device)
                    hidden = model.forward_hidden(x)
                    loss, acc = chunked_lm_loss(
                        hidden, y, model.out_head,
                        chunk_size=ce_chunk_size, compute_acc=True)
                    val_acc_total  += acc
                    val_loss_total += loss
            val_time = time.time() - t1
            val_times.append(val_time)
            va_l = (val_loss_total / len(val_loader)).item()
            va_a = (val_acc_total  / len(val_loader)).item()
            va_p = math.exp(va_l)
            # Tokenizer-independent views of the same loss.
            va_bpc  = (va_l / ln2 / avg_chars) if avg_chars == avg_chars else float("nan")
            va_wppl = (math.exp(min(va_l * toks_per_word, 60.0))
                       if toks_per_word == toks_per_word else float("nan"))

            train_losses.append(tr_l);  val_losses.append(va_l)
            train_ppls.append(tr_p);    val_ppls.append(va_p)
            train_accs.append(tr_a);    val_accs.append(va_a)

            _log(
                f,
                (f"Ep{epoch:3d} | "
                 f"train_loss {tr_l:.3f}, ppl {tr_p:.3f} ({train_time:.1f}s) | "
                 f"val_loss   {va_l:.3f}, ppl {va_p:.3f} ({val_time:.1f}s) | "
                 f"val_bpc {va_bpc:.3f}, val_wordppl {va_wppl:.1f} | "
                 f"updates {global_update}/{total_updates}")
            )

            # Free-running (autoregressive) samples: low teacher-forced val loss
            # above can coexist with incoherent generation here -- that gap is
            # the point of printing both.
            if val_tokens is not None:
                try:
                    _log(f, free_running_report(
                        model, val_tokens, _DECODE, device, cfg["context_length"]))
                except Exception as e:
                    _log(f, f"(free-running sample skipped: {e})")

            # ---- save best-by-val-loss checkpoint for later generation ----
            if va_l < best_val:
                best_val = va_l
                epochs_since_best = 0
                os.makedirs(save_dir, exist_ok=True)
                best_path = os.path.join(save_dir, f"lm_{attn_type}.pt")
                torch.save({
                    "attn_type":      attn_type,
                    "cfg":            cfg,
                    "state_dict":     clean_state_dict(model),
                    # Record the tokenizer actually used: the custom 16k BPE file
                    # if present, else tiktoken "gpt2". Inference keys off this.
                    "tokenizer":      (_TOKENIZER_PATH if os.path.exists(_TOKENIZER_PATH)
                                       else "gpt2"),
                    "context_length": cfg["context_length"],
                    "epoch":          epoch,
                    "val_loss":       va_l,
                    "val_ppl":        va_p,
                }, best_path)
                _log(f, f"        ↳ saved best (val_loss {va_l:.3f}, ppl {va_p:.1f}) -> {best_path}")
            else:
                epochs_since_best += 1
                if epochs_since_best >= 2:
                    _log(f, f"Early stopping: 2 consecutive epochs without improvement over best val_loss {best_val:.3f}")
                    break

            # End-of-epoch cleanup: free cached MPS blocks before the next epoch.
            if device == "mps" and hasattr(torch.mps, "empty_cache"):
                torch.mps.empty_cache()

        _log(f, "-" * 72)
        _log(f, f"Log saved to: {os.path.abspath(out_path)}")

    return {
        "train_loss": train_losses, "val_loss": val_losses,
        "train_ppl": train_ppls,   "val_ppl": val_ppls,
        "train_acc": train_accs,   "val_acc": val_accs,
        "train_time": train_times, "val_time": val_times,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--attn-type", choices=["race", "gpt", "angular"], default="race")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum-steps", type=int, default=1,
                        help="Accumulate gradients over this many batches "
                             "before each optimizer step, to simulate a "
                             "larger effective batch size at lower peak "
                             "memory (effective batch = batch-size * "
                             "grad-accum-steps).")
    parser.add_argument("--ce-chunk-size", type=int, default=4096,
                        help="Token-chunk size for the LM-head cross-entropy "
                             "loss. Smaller chunks lower peak memory at long "
                             "context lengths (the full [B*T, vocab_size] "
                             "logits tensor is otherwise several GiB) at "
                             "some recompute cost.")
    parser.add_argument("--dataset", choices=["wikitext", "wikitext2", "ptb"], default="wikitext")
    parser.add_argument("--save-dir", default="checkpoints")
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--num-workers", type=int, default=NUM_WORKERS,
                        help="DataLoader worker processes (0 = load in main "
                             "process). Note: __getitem__ here is a trivial "
                             "tensor slice, so >0 rarely speeds training up.")
    parser.add_argument("--context-length", type=int, default=CONFIG["context_length"],
                        help="Sequence length (T) for training windows, "
                             "position embeddings, and the causal mask.")
    args = parser.parse_args()

    device = pick_device()
    _set_worker_globals(args.num_workers)
    print(f"DataLoader workers: {NUM_WORKERS}"
          + (" (fork context)" if NUM_WORKERS else ""))

    CONFIG["context_length"] = args.context_length

    if args.dataset == "wikitext":
        train_loader, val_loader = load_wikitext(batch_size=args.batch_size)
    elif args.dataset == "wikitext2":
        train_loader, val_loader = load_wikitext(
            batch_size=args.batch_size, config_name="wikitext-2-raw-v1")
    else:
        train_loader, val_loader = load_ptb(
            context_len=args.context_length, batch_size=args.batch_size)

    attn_type = _gate_attn_type(args.attn_type, CONFIG["context_length"])

    print(f"Training {attn_type} model...")
    torch.manual_seed(args.seed)
    model = LMModel(CONFIG, attn_type=attn_type, device=device)
    # torch.compile on MPS allocates multi-GB of system RAM building Inductor
    # graphs/kernels at first invocation -- on this 16 GB host that drove RSS
    # to ~13 GB right at "Epoch 1" entry. Skip compile on MPS; CUDA still gets it.
    if device == "cuda":
        model = torch.compile(model)
    print(sum(p.numel() for p in model.parameters() if p.requires_grad))
    model.to(device)
    # Decoupled weight decay: only 2-D matmul weights are decayed. Decaying
    # LayerNorm gains/biases (1-D) shrinks them toward 0 and hurts; the tied
    # token-embedding matrix is 2-D so it is correctly included.
    decay, no_decay = [], []
    for _n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (decay if p.dim() >= 2 else no_decay).append(p)
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.999), eps=1e-8,
    )

    train_model_simple(
        model, train_loader, val_loader, optimizer, device,
        num_epochs=args.epochs, cfg=CONFIG, attn_type=attn_type, save_dir=args.save_dir,
        grad_accum_steps=args.grad_accum_steps, ce_chunk_size=args.ce_chunk_size,
    )


if __name__ == "__main__":
    main()
