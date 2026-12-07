"""Backbone selection for the pipeline (reports/baselines_c2v3/PROTOCOL.md §7.3 in the workspace):
CLIP ViT-B/16, X-CLIP B/16, DINOv2 ViT-B/14 and ViT-B/16 under one recipe.

    metrics.py   mAUROC and the extended metrics, thresholds, early-stopping rule (no torch)
    data.py      evaluation sets, frame indices, shard reading (no torch at import)
    models.py    the four encoders behind one interface, head, parameter groups
    extract.py   step 1: frozen video features, one pass per set, all encoders
    probe.py     step 1: linear / MLP(512) heads on the frozen features
    finetune.py  step 2 / 3: full fine-tuning
    score.py     score fine-tuned checkpoints, one pass per set for all of them
    r0.py        pre-run record: built configuration, data checks, overfit and timing
    report.py    tables and the selection score from the saved runs
"""
ENCODERS = ("clip_b16", "xclip_b16", "dinov2_b14", "vit_b16")
