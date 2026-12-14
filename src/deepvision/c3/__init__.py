"""C3: three branches (S spatial, T temporal, F frequency) on a FROZEN encoder, each branch with its own invariance
pairs (reports/c3_protocol.md in the workspace; roadmap approved 2026-12-14).

    dct.py     F input: 8x8 orthonormal DCT of the luma of the C2 frames -> 49 cell tokens x 126 (no grad)
    model.py   frozen token encoder (ViT-B/16 timm, CLIP-B/16 vision tower) and the C3 head with ablation flags
    loss.py    BCE + beta * per-branch BCE + lambda * pair MSE (per branch / fused / role-swapped)
    data.py    sets (C2 v3 shards + C1 variant shards), token cache reader, pair sampler (no torch at import)
    cache.py   token + DCT cache, fp16, one .npy pair per shard, resumable
    train.py   training from the cache (AdamW, cosine, early stopping PROTOCOL §3b)
    score.py   test sets streamed once: encoder pass shared by every head; test tokens never cached
    r0.py      pre-run record (§7): configuration printed from the built model, parameter counts, data checks
"""
ENCODERS = ("vit_b16", "clip_b16")
BRANCHES = ("S", "T", "F")
