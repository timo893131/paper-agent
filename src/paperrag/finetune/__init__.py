"""Fine-tuning the embedding model on in-domain (query, passage) pairs.

Split by paper: the 25 evaluation papers are the test set and never appear in training;
train and validation papers come from a separate, pinned list (evals/finetune_split.yaml).
"""
