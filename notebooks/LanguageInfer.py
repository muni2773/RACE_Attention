import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import argparse
import math
import itertools
import torch
import tiktoken
from torch import nn
import torch.nn.functional as F
from torch.nn import GELU


CONFIG = {
    "vocab_size": 50257,    # Vocabulary size
    "context_length": 128, # Context length.
    "emb_dim": 128,         # Embedding dimension
    "n_heads": 2,          # Number of attention heads
    "n_layers": 2,         # Number of layers
    "drop_rate": 0.1,       # Dropout rate
    "qkv_bias": False,       # Query-Key-Value bias
    "K": 2,                  # Number of Hyperplanes
    "L": 2,                  # Number of Hash Functions
    "M": 1                  # Number of ensembles
}


RACE_MIN_CONTEXT = 50000  # keep in sync with LanguageTrain.py's _gate_attn_type:
                          # RACE only pays off at context >= this; softmax otherwise.


def _query_context_length(prompt, max_new_tokens):
    """Token-count estimate for gating, ahead of picking (and loading) a
    checkpoint. Prefers the custom BPE (what training used) if present, else
    tiktoken gpt2. Total context = prompt tokens + generated tokens, since
    that's the full sequence length attention must span by the end of
    generation."""
    custom_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "tokenizer_wikitext_16384.json",
    )
    if os.path.exists(custom_path):
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(custom_path)
        n_prompt = len(tok.encode(prompt).ids)
    else:
        enc = tiktoken.get_encoding("gpt2")
        n_prompt = len(enc.encode(prompt, allowed_special={"<|endoftext|>"}))
    return n_prompt + max_new_tokens


def _select_checkpoint(prompt, max_new_tokens, race_checkpoint, softmax_checkpoint,
                       threshold=RACE_MIN_CONTEXT):
    """Enforce: use the RACE checkpoint only when this query's context is
    >= threshold, the softmax ('gpt') checkpoint otherwise. Mirrors
    LanguageTrain.py's _gate_attn_type, applied per-query instead of once
    at training time since attention type is baked into a checkpoint's
    trained weights and can't be swapped inside a loaded model."""
    ctx = _query_context_length(prompt, max_new_tokens)
    if ctx >= threshold:
        print(f"Query context {ctx} >= {threshold}: using RACE checkpoint ({race_checkpoint})")
        return race_checkpoint
    print(f"Query context {ctx} < {threshold}: using softmax checkpoint ({softmax_checkpoint})")
    return softmax_checkpoint


def pick_device():
    if torch.cuda.is_available():
        dev = "cuda"
    elif torch.backends.mps.is_available():
        dev = "mps"
    else:
        dev = "cpu"
    print(f"Using device: {dev}")
    return dev


class LMModel(nn.Module):
    def __init__(self, cfg, attn_type="gpt", device="cpu"):
        """
        attn_type ∈ {"gpt","angular","race"}
        """
        super().__init__()
        self.attn_type = attn_type
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb= nn.Dropout(cfg["drop_rate"])
        self.final_norm = nn.LayerNorm(cfg["emb_dim"])
        self.out_head   = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)
        # Weight tying: must match LanguageTrain's LMModel so the saved
        # state_dict (where tok_emb and out_head share storage) reloads cleanly.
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

        # build n_layers of whichever block. RACE blocks need to be looped
        # over individually (not nn.Sequential) so forward_prefill/forward_step
        # can thread a per-layer cache through -- ModuleList uses the same
        # "0","1",... child names as Sequential, so state_dict keys are
        # unaffected and existing checkpoints still load.
        layers = [AttnBlock(cfg) for _ in range(cfg["n_layers"])]
        self.blocks = nn.ModuleList(layers) if attn_type == "race" else nn.Sequential(*layers)

    def forward(self, x):
        B, T = x.shape
        pos = torch.arange(T, device=x.device).unsqueeze(0)
        x = self.tok_emb(x) + self.pos_emb(pos)
        x = self.drop_emb(x)
        if self.attn_type == "race":
            for block in self.blocks:
                x = block(x)
        else:
            x = self.blocks(x)
        # generate() only ever needs the last position's logits; running
        # out_head over the full [B, T, emb_dim] sequence materializes a
        # [B, T, vocab_size] tensor every decode step (e.g. ~3.3GB at
        # T=51000, vocab=16384) just to slice one row out of it.
        x = self.final_norm(x[:, -1:, :])
        return self.out_head(x)

    def forward_prefill(self, x):
        """RACE only: process an initial chunk of token ids [B,T] and return
        (logits[B,1,V], cache) -- cache is a list of per-layer (A,B) states
        to seed forward_step()'s O(1) incremental decoding."""
        assert self.attn_type == "race", "forward_prefill is RACE-only"
        B, T = x.shape
        pos = torch.arange(T, device=x.device).unsqueeze(0)
        h = self.drop_emb(self.tok_emb(x) + self.pos_emb(pos))
        cache = []
        for block in self.blocks:
            h, state = block.forward_prefill(h)
            cache.append(state)
        out = self.final_norm(h[:, -1:, :])
        return self.out_head(out), cache

    def forward_step(self, x_last, cache, pos):
        """RACE only: O(1) update given the single newest token id x_last
        [B,1], its absolute sequence position `pos`, and the per-layer cache
        from forward_prefill()/forward_step(). Returns (logits[B,1,V], cache)."""
        assert self.attn_type == "race", "forward_step is RACE-only"
        pos_ids = torch.full((x_last.shape[0], 1), pos, device=x_last.device, dtype=torch.long)
        h = self.drop_emb(self.tok_emb(x_last) + self.pos_emb(pos_ids))
        new_cache = []
        for block, state in zip(self.blocks, cache):
            h, state = block.forward_step(h, state)
            new_cache.append(state)
        out = self.final_norm(h)
        return self.out_head(out), new_cache

# ----------------------------------- RACE Model ------------------------------------------

_RACE_KERNEL = None
_RACE_KERNEL_FAILED = False
_RACE_KERNEL_HEALTHY = None  # None = not probed yet, else bool

_KERNELS_CPU_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "kernels", "cpu"
)


def _race_kernel_healthy():
    """A JIT extension that imports fine can still crash the interpreter --
    on this repo's own torch 2.12/macOS-arm64 combo, race_prefix_mean_flat
    segfaults on its very first call (reproduces with the unmodified kernel
    source, so it's a pre-existing OpenMP/ABI issue, not something wired up
    here). A native segfault can't be caught with try/except, so probe it
    once in a throwaway subprocess before ever trusting it in-process."""
    global _RACE_KERNEL_HEALTHY
    if _RACE_KERNEL_HEALTHY is not None:
        return _RACE_KERNEL_HEALTHY
    import subprocess
    import sys
    probe = (
        "import torch\n"
        "from race_ext import load_race\n"
        "race = load_race(verbose=False)\n"
        "w = torch.ones(2, 3, dtype=torch.float32)\n"
        "v = torch.ones(2, 3, 4, dtype=torch.float32)\n"
        "race.race_prefix_mean_flat_state(w, v, 1e-6)\n"
        "print('OK')\n"
    )
    try:
        env = dict(os.environ, KMP_DUPLICATE_LIB_OK="TRUE")
        result = subprocess.run(
            [sys.executable, "-c", probe],
            cwd=_KERNELS_CPU_DIR, env=env,
            capture_output=True, text=True, timeout=120,
        )
        _RACE_KERNEL_HEALTHY = (result.returncode == 0 and "OK" in result.stdout)
        if not _RACE_KERNEL_HEALTHY:
            print("race_ext CPU kernel probe failed "
                  f"(returncode={result.returncode}); falling back to PyTorch cumsum. "
                  f"stderr tail: {result.stderr[-500:]}")
    except Exception as e:
        print(f"race_ext CPU kernel probe errored ({e}); falling back to PyTorch cumsum.")
        _RACE_KERNEL_HEALTHY = False
    return _RACE_KERNEL_HEALTHY


def _load_race_kernel():
    """Lazily JIT-load the CPU race_pref extension (kernels/cpu/race_pref.cpp),
    after confirming in a subprocess probe that it won't segfault. Returns
    None if it can't be built or fails the health probe, so callers fall
    back to the pure-PyTorch path instead of crashing."""
    global _RACE_KERNEL, _RACE_KERNEL_FAILED
    if _RACE_KERNEL is not None or _RACE_KERNEL_FAILED:
        return _RACE_KERNEL
    if not _race_kernel_healthy():
        _RACE_KERNEL_FAILED = True
        return None
    try:
        import sys
        if _KERNELS_CPU_DIR not in sys.path:
            sys.path.insert(0, _KERNELS_CPU_DIR)
        os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
        from race_ext import load_race
        _RACE_KERNEL = load_race(verbose=False)
    except Exception as e:
        print(f"race_ext CPU kernel unavailable ({e}); falling back to PyTorch cumsum.")
        _RACE_KERNEL_FAILED = True
        _RACE_KERNEL = None
    return _RACE_KERNEL


def _race_kernel_available():
    return _load_race_kernel() is not None


def _race_prefix_mean_kernel(probsK, V2, eps):
    """Fused CPU replacement for the causal cumsum below: probsK[N,T,L,R],
    V2[N,T,d_k] -> E[N,T,L,R,d_k], A_final[N,L,R], B_final[N,L,R,d_k].
    Runs on CPU regardless of probsK/V2's device (only the CPU extension
    exists; kernels/gpu is CUDA-only and doesn't apply on Apple Silicon)."""
    N, T, L, R = probsK.shape
    dk = V2.shape[-1]
    race = _load_race_kernel()
    orig_device, orig_dtype = probsK.device, V2.dtype

    w = probsK.permute(0, 2, 3, 1).reshape(N * L * R, T).contiguous().to("cpu", torch.float32)
    v = (V2.unsqueeze(1).unsqueeze(1).expand(N, L, R, T, dk)
         .reshape(N * L * R, T, dk).contiguous().to("cpu", torch.float32))

    E_flat, A_final_flat, B_final_flat = race.race_prefix_mean_flat_state(w, v, eps)

    E = (E_flat.view(N, L, R, T, dk).permute(0, 3, 1, 2, 4)
         .contiguous().to(orig_device, orig_dtype))
    A_final = A_final_flat.view(N, L, R).to(orig_device, orig_dtype)
    B_final = B_final_flat.view(N, L, R, dk).to(orig_device, orig_dtype)
    return E, A_final, B_final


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

    def _project(self, Khf, Vhf, Qhf):
        """Shared prefix of forward()/forward_prefill()/forward_step(): project
        K/Q into soft-hash bucket probabilities. Returns
        (probsK, probsQ, V2, N, T) each [N,T,L,R] / [N,T,d_k], agnostic to
        share_planes (both branches converge to the same output shapes)."""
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
        return probsK, probsQ, V2, N, T

    def forward(self, Khf, Vhf, Qhf):
        """Full causal forward over T, gradient-safe (used by training).
        Delegates to forward_prefill() and discards the cache."""
        out, _ = self.forward_prefill(Khf, Vhf, Qhf)
        return out

    def forward_prefill(self, Khf, Vhf, Qhf, use_kernel=None):
        """Causal forward over an initial chunk of T positions. Returns
        (out[M,B,T,H,d_k], state) where state=(A,B) are the running
        prefix-sum totals as of position T-1 -- the seed for forward_step()'s
        O(1) incremental decoding."""
        M, B, T, H, dk = Khf.shape
        probsK, probsQ, V2, N, T = self._project(Khf, Vhf, Qhf)
        L, R = self.L, self.R
        eps = 1e-6

        if use_kernel is None:
            # Autograd isn't wired through the kernel, so only take it when
            # no gradient is needed (inference); training keeps the original
            # cumsum path unchanged. And only when K/V/Q are already on CPU:
            # on MPS, measured end-to-end on the real checkpoint (T=~75000),
            # the kernel path is slower (1.81s vs 1.02s) than MPS's native
            # cumsum -- the CPU<->MPS transfer plus replicating V across L*R
            # buckets outweighs the fused-loop win. The kernel earns its
            # keep on genuine CPU inference (measured ~18x over the PyTorch
            # cumsum reference at NS=48,T=20000,D=64), not as a detour to
            # accelerate MPS.
            use_kernel = (
                not torch.is_grad_enabled()
                and Khf.device.type == "cpu"
                and _race_kernel_available()
            )

        if use_kernel:
            E_pref, A_final, B_final = _race_prefix_mean_kernel(probsK, V2, eps)
        else:
            A_pref = probsK.cumsum(dim=1)                                    # [N, T, L, R]
            B_pref = (probsK.unsqueeze(-1) * V2.unsqueeze(2).unsqueeze(3)).cumsum(dim=1)  # [N, T, L, R, d_k]
            E_pref = B_pref.div(A_pref.unsqueeze(-1).add(eps))               # [N, T, L, R, d_k]
            A_final = A_pref[:, -1]
            B_final = B_pref[:, -1]

        S = L * R

        # lookup via one batched bmm
        out2 = torch.bmm(
            probsQ.view(N*T, 1, S),            # [N*T, 1, S]
            E_pref.contiguous().view(N*T, S, dk)            # [N*T, S, d_k]
        ).view(N, T, dk)                       # --> [N, T, d_k]

        # reshape back --> [M, B, T, H, d_k]
        out = out2.view(M, B, H, T, dk).permute(0,1,3,2,4)
        return out, (A_final, B_final)

    def forward_step(self, Khf, Vhf, Qhf, state):
        """O(1) incremental update for a single new position (T=1), given the
        (A,B) cache from forward_prefill()/forward_step(). Never touches the
        prior T positions -- avoids the O(T) recompute that forward_prefill
        pays once per generate() call, not once per token."""
        M, Bsz, T, H, dk = Khf.shape
        assert T == 1, "forward_step handles exactly one new position at a time"
        probsK, probsQ, V2, N, T = self._project(Khf, Vhf, Qhf)
        L, R = self.L, self.R
        A_prev, B_prev = state

        w = probsK[:, 0]                                                  # [N, L, R]
        v = V2[:, 0]                                                       # [N, d_k]
        A_state = A_prev + w                                               # [N, L, R]
        B_state = B_prev + w.unsqueeze(-1) * v.unsqueeze(1).unsqueeze(1)   # [N, L, R, d_k]
        E = B_state.div(A_state.unsqueeze(-1).add(1e-6))                   # [N, L, R, d_k]

        S = L * R
        out2 = torch.bmm(
            probsQ.view(N, 1, S),
            E.contiguous().view(N, S, dk)
        ).view(N, 1, dk)
        out = out2.view(M, Bsz, H, 1, dk).permute(0, 1, 3, 2, 4)
        return out, (A_state, B_state)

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

    def _qkv(self, x):
        B, T, _ = x.shape
        Q = self.q(x).view(B, T, self.h, self.d_k)
        K = self.k(x).view(B, T, self.h, self.d_k)
        V = self.v(x).view(B, T, self.h, self.d_k)
        pack = lambda z: z.unsqueeze(0).expand(self.M, -1, -1, -1, -1)
        return pack(K), pack(V), pack(Q), B, T

    def _merge(self, out_h, B, T):
        # merge ensembles & heads: [M,B,T,H,d_k] -> [B,T,H*d_k].
        # mean(0) alone already yields [B,T,H,d_k], the right order to
        # flatten heads per position -- no permute needed (a prior version
        # here added .permute(0,2,1,3) before the view, which reads the
        # flattened [B,H,T,d_k] buffer back out as [B,T,H*d_k]: that scrambles
        # heads across positions in a way that depends on the *current* T,
        # so it entangled different generation steps instead of being causal
        # per position).
        return out_h.mean(0).contiguous().view(B, T, -1)

    def forward(self, x):
        Khf, Vhf, Qhf, B, T = self._qkv(x)
        out_h = self.ace(Khf, Vhf, Qhf)       # [M, B, T, H, d_k]
        out   = self._merge(out_h, B, T)
        return self.drop(self.o(out))

    def forward_prefill(self, x):
        """Process an initial chunk of T positions; returns (out, state)."""
        Khf, Vhf, Qhf, B, T = self._qkv(x)
        out_h, state = self.ace.forward_prefill(Khf, Vhf, Qhf)
        out = self._merge(out_h, B, T)
        return self.drop(self.o(out)), state

    def forward_step(self, x, state):
        """O(1) update for a single new position; x is [B,1,d]."""
        Khf, Vhf, Qhf, B, T = self._qkv(x)
        out_h, state = self.ace.forward_step(Khf, Vhf, Qhf, state)
        out = self._merge(out_h, B, T)
        return self.drop(self.o(out)), state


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

    def _ff(self, x, h):
        x = self.norm2(x)
        x = self.ff(x)
        return self.drop(x) + h

    def forward_prefill(self, x):
        h = x
        x = self.norm1(x)
        x, state = self.att.forward_prefill(x)
        x = self.drop(x) + h
        return self._ff(x, x), state

    def forward_step(self, x, state):
        h = x
        x = self.norm1(x)
        x, state = self.att.forward_step(x, state)
        x = self.drop(x) + h
        return self._ff(x, x), state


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


# ==================================================
# Load a saved checkpoint & run autoregressive generation
# ==================================================

@torch.no_grad()
def load_lm(path, device):
    """Rebuild a trained LMModel from a checkpoint saved by train_model_simple."""
    ckpt  = torch.load(path, map_location=device, weights_only=False)
    model = LMModel(ckpt["cfg"], attn_type=ckpt["attn_type"], device=device).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


@torch.no_grad()
def generate(model, idx, max_new_tokens, context_length, temperature=1.0, top_k=None):
    """Sample `max_new_tokens` tokens autoregressively. `idx` is [B, T] token ids."""
    model.eval()

    # RACE has no sliding-window eviction for its incremental cache (the
    # (A,B) prefix-sum state can only grow, never forget), so only use it
    # when the whole generation fits inside context_length -- otherwise fall
    # back to the original full-recompute-per-step path, which re-slices
    # idx_cond and so truncates correctly.
    use_race_cache = (
        getattr(model, "attn_type", None) == "race"
        and idx.shape[1] + max_new_tokens <= context_length
    )
    if getattr(model, "attn_type", None) == "race" and not use_race_cache:
        print("generate(): prompt + max_new_tokens exceeds context_length; "
              "disabling incremental RACE cache (no sliding-window eviction) "
              "and falling back to full recompute per step.")

    cache = None
    for _ in range(max_new_tokens):
        if use_race_cache:
            if cache is None:
                # Prefill once: builds the running per-layer (A,B) prefix-sum
                # state so every later step is an O(1) update instead of a
                # full O(T) recompute over the whole growing context.
                idx_cond = idx[:, -context_length:]
                logits, cache = model.forward_prefill(idx_cond)
            else:
                pos = idx.shape[1] - 1   # absolute position of the last-appended token
                logits, cache = model.forward_step(idx[:, -1:], cache, pos)
            logits = logits[:, -1, :]
        else:
            idx_cond = idx[:, -context_length:]            # never exceed the trained context
            logits   = model(idx_cond)[:, -1, :]           # last-step logits [B, V]
        logits   = logits / max(temperature, 1e-6)
        if top_k is not None:
            v, _   = torch.topk(logits, min(top_k, logits.size(-1)))
            logits = logits.masked_fill(logits < v[:, -1:], float("-inf"))
        probs    = torch.softmax(logits, dim=-1)
        idx_next = torch.multinomial(probs, num_samples=1)
        idx      = torch.cat([idx, idx_next], dim=1)
        # Without the RACE cache, idx_cond's length grows by one token every
        # step, so the O(T) prefix-sum buffers (BatchedACE.forward) never
        # come back the same shape twice. MPS's caching allocator can't
        # reuse the previous step's freed blocks against a new size, so they
        # pile up instead of being reclaimed -- unified memory (backing both
        # process RSS and the OS swapfile) ratchets toward the machine's
        # full capacity over a long generation loop. Release them explicitly
        # every step. (Not needed on the cached path: state tensors stay a
        # fixed [N,L,R]/[N,L,R,d_k] shape across steps.)
        if not use_race_cache and idx.device.type == "mps" and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()
    return idx


def _load_tokenizer_for_ckpt(ckpt):
    """Return (encode, decode) matching the tokenizer the model was trained
    with. LanguageTrain trains on a custom 16k BPE (tokenizer_wikitext_16384.json)
    but records "gpt2" in the checkpoint, so trust cfg["vocab_size"] over the
    stored name: a non-50257 vocab means the custom BPE, and decoding those ids
    with tiktoken gpt2 produces garbage."""
    vocab = ckpt["cfg"]["vocab_size"]
    custom_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "tokenizer_wikitext_16384.json",
    )
    if vocab != 50257 and os.path.exists(custom_path):
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(custom_path)
        if tok.get_vocab_size() == vocab:
            print(f"Tokenizer: {custom_path} (vocab={vocab})")
            return (lambda s: tok.encode(s).ids,
                    lambda ids: tok.decode(ids))
        raise ValueError(
            f"{custom_path} vocab={tok.get_vocab_size()} != checkpoint vocab={vocab}")
    enc = tiktoken.get_encoding(ckpt["tokenizer"])
    print(f"Tokenizer: tiktoken {ckpt['tokenizer']} (vocab=50257)")
    return (lambda s: enc.encode(s), lambda ids: enc.decode(ids))


@torch.no_grad()
def complete(prompt, model, ckpt, device, max_new_tokens=50, temperature=0.8, top_k=40):
    """Tokenize a prompt, generate, and decode back to text using the same
    tokenizer the checkpoint was trained with."""
    encode, decode = _load_tokenizer_for_ckpt(ckpt)
    # WikiText-103 raw lines all begin with a space, so the byte-level BPE
    # learned space-prefixed word tokens ('ĠThe'). A sentence-initial prompt has
    # no leading space, so "The" splits into rare pieces ('T','he') the model
    # barely saw in training. Prepend a space to match the training distribution.
    if not prompt.startswith((" ", "\n")):
        prompt = " " + prompt
    ids = torch.tensor([encode(prompt)], dtype=torch.long, device=device)
    out = generate(model, ids, max_new_tokens, ckpt["context_length"], temperature, top_k)
    return decode(out[0].tolist())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("prompt", type=str)
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Explicit checkpoint path. Overrides the "
                             "RACE/softmax auto-gating below.")
    parser.add_argument("--race-checkpoint", type=str, default="checkpoints/lm_race.pt")
    parser.add_argument("--softmax-checkpoint", type=str, default="checkpoints/lm_gpt.pt")
    parser.add_argument("--max-new-tokens", type=int, default=50)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    args = parser.parse_args()

    device = pick_device()
    checkpoint = args.checkpoint or _select_checkpoint(
        args.prompt, args.max_new_tokens,
        args.race_checkpoint, args.softmax_checkpoint,
    )
    model, ckpt = load_lm(checkpoint, device)
    print(f'loaded epoch {ckpt["epoch"]} | val_ppl {ckpt["val_ppl"]:.1f}')
    print(complete(
        args.prompt, model, ckpt, device,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
    ))


if __name__ == "__main__":
    main()
