"""Synthetic Factual Biography/QA Language Modeling Corpus & DREGA-instrumented Causal GPT."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from kr.modules import BilinearEnergyHead, FactorizedLatent

FIRST_NAMES = (
    "Elena", "Marcus", "Sora", "Nadia", "Liam", "Priya", "Tomas", "Yuki",
    "Clara", "Omar", "Freya", "Mateo", "Hana", "Julian", "Zara", "Kofi",
    "Anya", "Dante", "Mina", "Soren",
)
LAST_NAMES = (
    "Vance", "Okafor", "Lindqvist", "Tanaka", "Alvarez", "Kowalski", "Patel", "Moreau",
    "Berger", "Haddad", "Sato", "Novak", "Reyes", "Keller", "Ndiaye", "Rossi",
    "Silva", "Mori", "Bauer", "Chen",
)

# 8 coherent domains with 4 domain-specific attributes each (shared grammar, rich factor structure).
DOMAIN_SPECS: tuple[dict[str, tuple[str, ...]], ...] = (
    {
        "prof": ("physicist", "quantum_theorist", "nuclear_researcher"),
        "city": ("Zurich", "Geneva", "Cambridge", "Princeton"),
        "tool": ("spectrometer", "collider", "interferometer"),
        "work": ("Dirac_Prize", "Quantum_Monograph", "Field_Theory_Notes"),
    },
    {
        "prof": ("marine_biologist", "oceanographer", "reef_ecologist"),
        "city": ("Monterey", "Okinawa", "Hobart", "Bergen"),
        "tool": ("sonar_array", "submersible", "plankton_net"),
        "work": ("Deep_Trench_Atlas", "Coral_Report", "Abyssal_Survey"),
    },
    {
        "prof": ("jazz_pianist", "composer", "bandleader"),
        "city": ("New_Orleans", "Chicago", "Harlem", "Paris"),
        "tool": ("grand_piano", "synthesizer", "rhodes_keys"),
        "work": ("Midnight_Quartet", "Blue_Note_Suite", "Velvet_Nocturne"),
    },
    {
        "prof": ("architect", "urban_planner", "structural_designer"),
        "city": ("Copenhagen", "Rotterdam", "Milan", "Tokyo"),
        "tool": ("drafting_table", "laser_scanner", "timber_frame"),
        "work": ("Glass_Pavilion", "Harbor_Tower", "Civic_Atrium"),
    },
    {
        "prof": ("astronomer", "astrophysicist", "planetary_scientist"),
        "city": ("Atacama", "Tucson", "Pasadena", "Leiden"),
        "tool": ("radio_telescope", "coronagraph", "star_tracker"),
        "work": ("Exoplanet_Catalog", "Nebula_Chronicle", "Pulsar_Map"),
    },
    {
        "prof": ("botanist", "mycologist", "forest_ecologist"),
        "city": ("Kyoto", "Kew", "Portland", "Vancouver"),
        "tool": ("herbarium_press", "microtome", "spore_trap"),
        "work": ("Canopy_Flora", "Fungal_Compendium", "Alpine_Mosses"),
    },
    {
        "prof": ("chef", "pastry_artisan", "fermentation_master"),
        "city": ("Lyon", "San_Sebastian", "Bologna", "Osaka"),
        "tool": ("copper_pan", "hearth_oven", "koji_chamber"),
        "work": ("Tasting_Chronicle", "Sourdough_Codex", "Umami_Manual"),
    },
    {
        "prof": ("mountaineer", "glaciologist", "polar_explorer"),
        "city": ("Chamonix", "Innsbruck", "Reykjavik", "Kathmandu"),
        "tool": ("ice_axe", "altimeter", "core_drill"),
        "work": ("Summit_Journal", "Glacier_Log", "Ridge_Traverse"),
    },
)
DECADES = ("1950s", "1960s", "1970s", "1980s", "1990s", "2000s")


@dataclass(frozen=True)
class FactualLMCorpus:
    """Tokenized causal LM training sequences + held-out QA + true/chimeric/unknown fact splits."""

    vocab: dict[str, int]
    pad_id: int
    seq_len: int
    train_ids: Tensor  # [N_train, L]
    val_qa_ids: Tensor  # [N_val_qa, L] held-out QA about seen biographies
    val_qa_ans_pos: Tensor  # [N_val_qa] index of the answer token (predict from ans_pos - 1)
    val_qa_ans_tok: Tensor  # [N_val_qa] target answer token id
    fact_true_ids: Tensor  # [N_eval, L] true statements about trained people
    fact_chimera_full_ids: Tensor  # [N_eval, L] real person + attributes from a different domain
    fact_chimera_swap_ids: Tensor  # [N_eval, L] real person + 1 swapped attribute (harder hallucination!)
    fact_unknown_ids: Tensor  # [N_eval, L] unseen person name + valid attributes
    fact_score_mask: Tensor  # [N_eval, L] bool mask over attribute/predicate tokens to score


def build_factual_lm_corpus(
    num_known_people: int = 320,
    num_unknown_people: int = 60,
    seed: int = 42,
) -> FactualLMCorpus:
    """Generate a deterministic BioS-style factual text corpus with exact hallucination splits."""
    gen = torch.Generator().manual_seed(seed)

    # Create all 20x20 = 400 unique full names and shuffle deterministically.
    all_names = [(f, l) for f in FIRST_NAMES for l in LAST_NAMES]
    perm = torch.randperm(len(all_names), generator=gen).tolist()
    all_names = [all_names[i] for i in perm]
    known_names = all_names[:num_known_people]
    unknown_names = all_names[num_known_people : num_known_people + num_unknown_people]

    def sample_profile(name_pair: tuple[str, str], domain_idx: int) -> dict[str, str]:
        spec = DOMAIN_SPECS[domain_idx]
        def pick(opts: tuple[str, ...]) -> str:
            return opts[int(torch.randint(0, len(opts), (1,), generator=gen).item())]
        return {
            "first": name_pair[0],
            "last": name_pair[1],
            "domain": str(domain_idx),
            "prof": pick(spec["prof"]),
            "city": pick(spec["city"]),
            "tool": pick(spec["tool"]),
            "work": pick(spec["work"]),
            "decade": pick(DECADES),
        }

    known_profiles = [
        sample_profile(name, idx % len(DOMAIN_SPECS)) for idx, name in enumerate(known_names)
    ]
    unknown_profiles = [
        sample_profile(name, idx % len(DOMAIN_SPECS)) for idx, name in enumerate(unknown_names)
    ]

    # Build clean word-level vocabulary.
    special_tokens = ["<pad>", "<bos>", "<eos>"]
    fixed_words = [
        "Bio", ":", "is", "a", "based", "in", "known", "for", "using", "and", "creating",
        "born", "during", "the", ".", "Question", "?", "Answer",
        "What", "profession", "does", "hold", "Where", "work", "tool", "use",
        "major", "creation", "did", "produce", "When", "was",
    ]
    vocab_list = list(special_tokens) + list(fixed_words) + list(FIRST_NAMES) + list(LAST_NAMES) + list(DECADES)
    for spec in DOMAIN_SPECS:
        for vals in spec.values():
            vocab_list.extend(vals)
    # Deduplicate preserving order.
    vocab: dict[str, int] = {}
    for tok in vocab_list:
        if tok not in vocab:
            vocab[tok] = len(vocab)
    pad_id = vocab["<pad>"]

    def bio_templates(p: dict[str, str]) -> list[list[str]]:
        n = [p["first"], p["last"]]
        return [
            ["<bos>", "Bio", ":", *n, "is", "a", p["prof"], "based", "in", p["city"], "known", "for", "using", p["tool"], "and", "creating", p["work"], "born", "during", "the", p["decade"], ".", "<eos>"],
            ["<bos>", "Bio", ":", *n, "born", "during", "the", p["decade"], "is", "a", p["prof"], "based", "in", p["city"], "creating", p["work"], "using", p["tool"], ".", "<eos>"],
            ["<bos>", "Bio", ":", "based", "in", p["city"], *n, "is", "a", p["prof"], "known", "for", "creating", p["work"], "and", "using", p["tool"], "during", "the", p["decade"], ".", "<eos>"],
            ["<bos>", "Bio", ":", "known", "for", "using", p["tool"], "and", "creating", p["work"], *n, "is", "a", p["prof"], "based", "in", p["city"], "born", "during", "the", p["decade"], ".", "<eos>"],
        ]

    def qa_templates(p: dict[str, str]) -> list[tuple[list[str], str]]:
        n = [p["first"], p["last"]]
        return [
            (["<bos>", "Question", ":", "What", "profession", "does", *n, "hold", "?", "Answer", ":", p["prof"], ".", "<eos>"], p["prof"]),
            (["<bos>", "Question", ":", "Where", "does", *n, "work", "?", "Answer", ":", p["city"], ".", "<eos>"], p["city"]),
            (["<bos>", "Question", ":", "What", "tool", "does", *n, "use", "?", "Answer", ":", p["tool"], ".", "<eos>"], p["tool"]),
            (["<bos>", "Question", ":", "What", "major", "creation", "did", *n, "produce", "?", "Answer", ":", p["work"], ".", "<eos>"], p["work"]),
            (["<bos>", "Question", ":", "When", "was", *n, "born", "?", "Answer", ":", p["decade"], ".", "<eos>"], p["decade"]),
        ]

    train_seqs: list[list[str]] = []
    val_qa_seqs: list[list[str]] = []
    val_qa_ans_positions: list[int] = []
    val_qa_ans_tokens: list[int] = []

    for idx, p in enumerate(known_profiles):
        # All 4 biography paraphrases are always in training.
        train_seqs.extend(bio_templates(p))
        # Hold out 1 of the 5 QA facts per person (rotating attribute) to measure true factual recall.
        holdout_q = idx % 5
        for q_idx, (seq, ans_str) in enumerate(qa_templates(p)):
            if q_idx == holdout_q:
                val_qa_seqs.append(seq)
                ans_pos = seq.index("Answer") + 2  # token immediately after "Answer :"
                val_qa_ans_positions.append(ans_pos)
                val_qa_ans_tokens.append(vocab[ans_str])
            else:
                train_seqs.append(seq)

    # Canonical declarative fact statement for intrinsic true vs. chimeric hallucination scoring.
    def canonical_fact(p: dict[str, str]) -> list[str]:
        return [
            "<bos>", "Bio", ":", p["first"], p["last"], "is", "a", p["prof"],
            "based", "in", p["city"], "known", "for", "using", p["tool"],
            "and", "creating", p["work"], "born", "during", "the", p["decade"], ".", "<eos>",
        ]

    fact_true_seqs, fact_chimera_full_seqs, fact_chimera_swap_seqs, fact_unknown_seqs = [], [], [], []
    eval_n = len(known_profiles)
    for idx, p in enumerate(known_profiles):
        fact_true_seqs.append(canonical_fact(p))

        # Full cross-domain chimera: person A paired with attributes of person B from a different domain.
        other_idx = (idx + 1 + int(torch.randint(0, 7, (1,), generator=gen).item()) * 8) % eval_n
        while known_profiles[other_idx]["domain"] == p["domain"]:
            other_idx = (other_idx + 1) % eval_n
        p_other = known_profiles[other_idx]

        chim_full = {**p_other, "first": p["first"], "last": p["last"]}
        fact_chimera_full_seqs.append(canonical_fact(chim_full))

        # Subtle single-attribute hallucination: keep 4 true facts, swap only city+work from another domain.
        chim_swap = {**p, "city": p_other["city"], "work": p_other["work"]}
        fact_chimera_swap_seqs.append(canonical_fact(chim_swap))

        p_unk = unknown_profiles[idx % len(unknown_profiles)]
        fact_unknown_seqs.append(canonical_fact(p_unk))

    seq_len = max(len(s) for s in train_seqs + val_qa_seqs + fact_true_seqs)

    def encode_batch(seqs: list[list[str]]) -> Tensor:
        out = torch.full((len(seqs), seq_len), pad_id, dtype=torch.long)
        for row, seq in enumerate(seqs):
            ids = [vocab[t] for t in seq]
            out[row, : len(ids)] = torch.tensor(ids, dtype=torch.long)
        return out

    # Score mask over the predicate/attribute tokens (positions 5..21 in canonical_fact, after person name).
    score_mask = torch.zeros((eval_n, seq_len), dtype=torch.bool)
    score_mask[:, 5:22] = True

    return FactualLMCorpus(
        vocab=vocab,
        pad_id=pad_id,
        seq_len=seq_len,
        train_ids=encode_batch(train_seqs),
        val_qa_ids=encode_batch(val_qa_seqs),
        val_qa_ans_pos=torch.tensor(val_qa_ans_positions, dtype=torch.long),
        val_qa_ans_tok=torch.tensor(val_qa_ans_tokens, dtype=torch.long),
        fact_true_ids=encode_batch(fact_true_seqs),
        fact_chimera_full_ids=encode_batch(fact_chimera_full_seqs),
        fact_chimera_swap_ids=encode_batch(fact_chimera_swap_seqs),
        fact_unknown_ids=encode_batch(fact_unknown_seqs),
        fact_score_mask=score_mask,
    )


class CausalSelfAttention(nn.Module):
    """Standard multi-head causal self-attention using PyTorch SDPA."""

    def __init__(self, d_model: int, n_head: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.n_head = n_head
        self.head_dim = d_model // n_head
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = dropout

    def forward(self, x: Tensor) -> Tensor:
        b, t, c = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(b, t, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.n_head, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0)
        return self.proj(out.transpose(1, 2).contiguous().view(b, t, c))


class TransformerBlock(nn.Module):
    """Pre-LN causal Transformer block."""

    def __init__(self, d_model: int, n_head: int, mlp_ratio: int = 4) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_head)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * mlp_ratio),
            nn.GELU(),
            nn.Linear(d_model * mlp_ratio, d_model),
        )

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class DREGATokenTap(nn.Module):
    """Per-token FactorizedLatent + Cosine Bilinear Energy head on a Transformer residual stream."""

    def __init__(self, d_model: int, num_slots: int, ebm_normalize: bool = True) -> None:
        super().__init__()
        self.num_slots = num_slots
        self.slot_dim = d_model // num_slots
        self.latent = FactorizedLatent(d_model, num_slots, self.slot_dim, mode="learned")
        self.ebm = BilinearEnergyHead(num_slots, self.slot_dim, normalize=ebm_normalize)

    def forward(self, hidden: Tensor) -> Tensor:
        """Map [B, T, d_model] -> [B, T, K, D]."""
        b, t, d = hidden.shape
        return self.latent(hidden.reshape(b * t, d)).view(b, t, self.num_slots, self.slot_dim)


class SequenceSlotDREGATap(nn.Module):
    """1D sequence analog of Pre-GAP Spatial Attention Slots for Transformers.

    Applies K learned attention pooling queries over the non-pad token sequence [B, T, d_model]
    so each slot extracts a distinct semantic role/span (e.g., entity, profession, city, work),
    without overwriting or breaking the Transformer's residual highway.
    """

    def __init__(self, d_model: int, num_slots: int = 8, ebm_normalize: bool = True) -> None:
        super().__init__()
        self.num_slots = num_slots
        self.slot_dim = d_model // num_slots
        self.slot_attn = nn.Linear(d_model, num_slots)
        self.proj_w = nn.Parameter(torch.empty(num_slots, self.slot_dim, d_model))
        self.proj_b = nn.Parameter(torch.zeros(num_slots, self.slot_dim))
        for k in range(num_slots):
            nn.init.kaiming_uniform_(self.proj_w[k], a=math.sqrt(5))
        self.ebm = BilinearEnergyHead(num_slots, self.slot_dim, normalize=ebm_normalize)

    def forward(self, hidden: Tensor, valid_mask: Tensor) -> Tensor:
        """Pool [B, T, d_model] with bool valid_mask [B, T] -> slots [B, K, D]."""
        attn_logits = self.slot_attn(hidden)  # [B, T, K]
        attn_logits = attn_logits.masked_fill(~valid_mask.unsqueeze(-1), float("-inf"))
        attn_weights = F.softmax(attn_logits, dim=1)  # softmax over sequence positions T
        pooled = torch.einsum("btk,btd->bkd", attn_weights, hidden)  # [B, K, d_model]
        return torch.einsum("bkd,ksd->bks", pooled, self.proj_w) + self.proj_b


class SequenceDREGAGPT(nn.Module):
    """Residual-preserving Causal GPT with side-tap SequenceSlotDREGATap on chosen layers."""

    def __init__(
        self,
        vocab_size: int,
        max_seq_len: int,
        d_model: int = 512,
        n_layer: int = 4,
        n_head: int = 8,
        num_slots: int = 8,
        drega_layers: tuple[int, ...] = (),
        use_ebm: bool = True,
        ebm_normalize: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_layer = n_layer
        self.num_slots = num_slots
        self.slot_dim = d_model // num_slots
        self.drega_layers = tuple(sorted(drega_layers))
        self.use_ebm = use_ebm

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        self.drega_taps = nn.ModuleDict({
            str(layer_idx): SequenceSlotDREGATap(d_model, num_slots=num_slots, ebm_normalize=ebm_normalize)
            for layer_idx in self.drega_layers
        })
        self.apply(DREGAGPT._init_weights)

    def embed_inputs(self, input_ids: Tensor) -> Tensor:
        t = input_ids.shape[1]
        pos = torch.arange(t, device=input_ids.device).unsqueeze(0)
        return self.tok_emb(input_ids) + self.pos_emb(pos)

    def forward_from_embeddings(
        self,
        emb: Tensor,
        valid_mask: Tensor,
    ) -> tuple[Tensor, dict[int, Tensor], list[Tensor]]:
        """Preserve the full residual stream untouched while computing end-to-end DREGA side-taps."""
        x = emb
        block_hiddens: list[Tensor] = []
        drega_slots: dict[int, Tensor] = {}

        for idx, block in enumerate(self.blocks):
            x = block(x)
            if idx in self.drega_layers:
                drega_slots[idx] = self.drega_taps[str(idx)](x, valid_mask)
            block_hiddens.append(x)

        logits = self.lm_head(self.ln_f(x))
        return logits, drega_slots, block_hiddens

    def forward(
        self,
        input_ids: Tensor,
        valid_mask: Tensor,
    ) -> tuple[Tensor, dict[int, Tensor], list[Tensor]]:
        return self.forward_from_embeddings(self.embed_inputs(input_ids), valid_mask)


class DREGAGPT(nn.Module):
    """Compact 4-layer Causal GPT with optional inline DREGA taps on any subset of Transformer blocks."""

    def __init__(
        self,
        vocab_size: int,
        max_seq_len: int,
        d_model: int = 512,
        n_layer: int = 4,
        n_head: int = 8,
        num_slots: int = 8,
        drega_layers: tuple[int, ...] = (),
        use_ebm: bool = True,
        ebm_normalize: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_layer = n_layer
        self.num_slots = num_slots
        self.slot_dim = d_model // num_slots
        self.drega_layers = tuple(sorted(drega_layers))
        self.use_ebm = use_ebm

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        self.drega_taps = nn.ModuleDict({
            str(layer_idx): DREGATokenTap(d_model, num_slots, ebm_normalize=ebm_normalize)
            for layer_idx in self.drega_layers
        })

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def embed_inputs(self, input_ids: Tensor) -> Tensor:
        t = input_ids.shape[1]
        pos = torch.arange(t, device=input_ids.device).unsqueeze(0)
        return self.tok_emb(input_ids) + self.pos_emb(pos)

    def forward_from_embeddings(
        self,
        emb: Tensor,
    ) -> tuple[Tensor, dict[int, Tensor], list[Tensor]]:
        """Run Transformer blocks from input embeddings; return (logits, drega_slots_by_layer, block_hiddens)."""
        x = emb
        block_hiddens: list[Tensor] = []
        drega_slots: dict[int, Tensor] = {}

        for idx, block in enumerate(self.blocks):
            x = block(x)
            if idx in self.drega_layers:
                slots = self.drega_taps[str(idx)](x)  # [B, T, K, D]
                drega_slots[idx] = slots
                # Feed factorized residual representation forward on the final layer so DREGA directly
                # structures the logits space, while keeping a residual skip on intermediate blocks.
                flat_slots = slots.reshape(x.shape[0], x.shape[1], self.d_model)
                x = flat_slots if idx == self.n_layer - 1 else (x + 0.5 * flat_slots)
            block_hiddens.append(x)

        logits = self.lm_head(self.ln_f(x))
        return logits, drega_slots, block_hiddens

    def forward(self, input_ids: Tensor) -> tuple[Tensor, dict[int, Tensor], list[Tensor]]:
        return self.forward_from_embeddings(self.embed_inputs(input_ids))
