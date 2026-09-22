#!/usr/bin/env python3
"""Generate reusable ESM-2 embeddings for Babayan benchmark proteins."""

import argparse
import hashlib
import os
from pathlib import Path

# Allow unsupported MPS operations to fall back to CPU if necessary.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import pandas as pd
import torch
from Bio import SeqIO
from transformers import (
    AutoModel,
    AutoTokenizer,
    __version__ as transformers_version,
)


PROJECT = Path(__file__).resolve().parents[1]

PROTEIN_FASTA = (
    PROJECT
    / "data/processed/modeling/babayan_proteins.fasta"
)

PROTEIN_INVENTORY = (
    PROJECT
    / "data/metadata/modeling/babayan_protein_inventory.csv"
)

MODEL_CONFIGS = {
    "35m": {
        "name": "facebook/esm2_t12_35M_UR50D",
        "tag": "t12_35m",
        "dim": 480,
    },
    "650m": {
        "name": "facebook/esm2_t33_650M_UR50D",
        "tag": "t33_650m",
        "dim": 1280,
    },
}

MODEL_REVISION = "main"
MAX_RESIDUES = 1022

# Set by configure_model() in main; defaults preserve historical 35M behavior.
MODEL_NAME = MODEL_CONFIGS["35m"]["name"]
EXPECTED_DIM = MODEL_CONFIGS["35m"]["dim"]
OUTPUT = PROJECT / "data/processed/modeling/babayan_esm2_t12_35m_protein_embeddings.npz"
OUTPUT_INDEX = PROJECT / "data/metadata/modeling/babayan_esm2_t12_35m_embedding_index.csv"
OUTPUT_RUN = PROJECT / "data/metadata/modeling/babayan_esm2_t12_35m_run.csv"


def configure_model(key):
    global MODEL_NAME, EXPECTED_DIM, OUTPUT, OUTPUT_INDEX, OUTPUT_RUN
    cfg = MODEL_CONFIGS[key]
    MODEL_NAME = cfg["name"]
    EXPECTED_DIM = cfg["dim"]
    tag = cfg["tag"]
    OUTPUT = PROJECT / f"data/processed/modeling/babayan_esm2_{tag}_protein_embeddings.npz"
    OUTPUT_INDEX = PROJECT / f"data/metadata/modeling/babayan_esm2_{tag}_embedding_index.csv"
    OUTPUT_RUN = PROJECT / f"data/metadata/modeling/babayan_esm2_{tag}_run.csv"


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for block in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def choose_device():
    if (
        hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
    ):
        return torch.device("mps")

    if torch.cuda.is_available():
        return torch.device("cuda")

    return torch.device("cpu")


def read_proteins():
    inventory = pd.read_csv(PROTEIN_INVENTORY)

    required = {
        "protein_key",
        "genbank_accession",
        "aa_length",
        "include_in_esm",
    }

    missing = required - set(inventory.columns)

    if missing:
        raise ValueError(
            "Protein inventory missing columns: "
            + ", ".join(sorted(missing))
        )

    usable = (
        inventory["include_in_esm"]
        .astype(str)
        .str.lower()
        .eq("true")
    )

    inventory = (
        inventory.loc[usable]
        .copy()
        .reset_index(drop=True)
    )

    fasta = {
        record.id: str(record.seq).upper()
        for record in SeqIO.parse(
            PROTEIN_FASTA,
            "fasta",
        )
    }

    if inventory["protein_key"].duplicated().any():
        raise ValueError(
            "Duplicate protein_key values in inventory"
        )

    missing_fasta = [
        key
        for key in inventory["protein_key"]
        if key not in fasta
    ]

    if missing_fasta:
        raise ValueError(
            f"{len(missing_fasta)} inventory proteins "
            "are missing from FASTA"
        )

    extra_fasta = (
        set(fasta)
        - set(inventory["protein_key"])
    )

    if extra_fasta:
        raise ValueError(
            f"{len(extra_fasta)} FASTA proteins "
            "are missing from inventory"
        )

    sequences = []

    for row in inventory.itertuples(index=False):
        sequence = fasta[row.protein_key]

        if len(sequence) != int(row.aa_length):
            raise ValueError(
                f"Length mismatch for {row.protein_key}: "
                f"inventory={row.aa_length}, "
                f"FASTA={len(sequence)}"
            )

        sequences.append(sequence)

    return inventory, sequences


def build_chunks(sequences):
    chunk_sequences = []
    chunk_protein_index = []
    chunk_start = []
    chunk_end = []

    for protein_index, sequence in enumerate(
        sequences
    ):
        for start in range(
            0,
            len(sequence),
            MAX_RESIDUES,
        ):
            end = min(
                start + MAX_RESIDUES,
                len(sequence),
            )

            chunk_sequences.append(
                sequence[start:end]
            )
            chunk_protein_index.append(
                protein_index
            )
            chunk_start.append(start)
            chunk_end.append(end)

    return (
        chunk_sequences,
        np.asarray(
            chunk_protein_index,
            dtype=np.int32,
        ),
        np.asarray(
            chunk_start,
            dtype=np.int32,
        ),
        np.asarray(
            chunk_end,
            dtype=np.int32,
        ),
    )


def atomic_save_npz(path, **arrays):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = path.with_suffix(
        ".tmp.npz"
    )

    np.savez_compressed(
        temporary,
        **arrays,
    )

    os.replace(
        temporary,
        path,
    )


def atomic_write_csv(frame, path):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    frame.to_csv(
        temporary,
        index=False,
    )

    os.replace(
        temporary,
        path,
    )


def clear_device_cache(device):
    if device.type == "mps":
        if hasattr(torch, "mps"):
            torch.mps.empty_cache()

    elif device.type == "cuda":
        torch.cuda.empty_cache()


def embed_batch(
    model,
    tokenizer,
    sequences,
    device,
):
    encoded = tokenizer(
        sequences,
        add_special_tokens=True,
        padding=True,
        return_attention_mask=True,
        return_special_tokens_mask=True,
        return_tensors="pt",
    )

    special_tokens = encoded.pop(
        "special_tokens_mask"
    )

    encoded = {
        key: value.to(device)
        for key, value in encoded.items()
    }

    special_tokens = special_tokens.to(
        device
    )

    with torch.inference_mode():
        output = model(**encoded)

    hidden = output.last_hidden_state

    valid = (
        encoded["attention_mask"].bool()
        & ~special_tokens.bool()
    )

    valid_float = valid.unsqueeze(-1).to(
        hidden.dtype
    )

    summed = (
        hidden
        * valid_float
    ).sum(dim=1)

    counts = valid_float.sum(dim=1)

    if torch.any(counts == 0):
        raise ValueError(
            "ESM tokenizer produced an empty "
            "residue sequence"
        )

    embeddings = (
        summed / counts
    ).float().cpu().numpy()

    return embeddings


def build_protein_embeddings(
    chunk_embeddings,
    chunk_protein_index,
    chunk_start,
    chunk_end,
    n_proteins,
):
    protein_embeddings = np.full(
        (n_proteins, EXPECTED_DIM),
        np.nan,
        dtype=np.float32,
    )

    for protein_index in range(
        n_proteins
    ):
        mask = (
            chunk_protein_index
            == protein_index
        )

        indices = np.flatnonzero(mask)

        if len(indices) == 0:
            raise ValueError(
                f"Protein {protein_index} "
                "has no chunks"
            )

        lengths = (
            chunk_end[indices]
            - chunk_start[indices]
        ).astype(np.float64)

        embeddings = (
            chunk_embeddings[indices]
            .astype(np.float64)
        )

        protein_embeddings[
            protein_index
        ] = np.average(
            embeddings,
            axis=0,
            weights=lengths,
        ).astype(np.float32)

    return protein_embeddings


def save_state(
    model_commit,
    fasta_hash,
    inventory_hash,
    protein_keys,
    protein_lengths,
    chunk_embeddings,
    chunk_completed,
    chunk_protein_index,
    chunk_start,
    chunk_end,
    protein_embeddings,
):
    atomic_save_npz(
        OUTPUT,
        model_name=np.asarray(
            MODEL_NAME
        ),
        model_revision=np.asarray(
            MODEL_REVISION
        ),
        model_commit=np.asarray(
            model_commit
        ),
        fasta_sha256=np.asarray(
            fasta_hash
        ),
        inventory_sha256=np.asarray(
            inventory_hash
        ),
        protein_keys=np.asarray(
            protein_keys
        ),
        protein_lengths=np.asarray(
            protein_lengths,
            dtype=np.int32,
        ),
        chunk_embeddings=(
            chunk_embeddings
        ),
        chunk_completed=(
            chunk_completed
        ),
        chunk_protein_index=(
            chunk_protein_index
        ),
        chunk_start=chunk_start,
        chunk_end=chunk_end,
        protein_embeddings=(
            protein_embeddings
        ),
        all_complete=np.asarray(
            bool(
                np.all(
                    chunk_completed
                )
            )
        ),
    )


def load_checkpoint(
    model_commit,
    fasta_hash,
    inventory_hash,
    protein_keys,
    chunk_protein_index,
    chunk_start,
    chunk_end,
):
    if not OUTPUT.exists():
        return None

    checkpoint = np.load(
        OUTPUT,
        allow_pickle=False,
    )

    checks = {
        "model_name": MODEL_NAME,
        "model_revision":
            MODEL_REVISION,
        "model_commit":
            model_commit,
        "fasta_sha256":
            fasta_hash,
        "inventory_sha256":
            inventory_hash,
    }

    for key, expected in checks.items():
        actual = str(
            checkpoint[key].item()
        )

        if actual != expected:
            raise ValueError(
                f"Existing ESM checkpoint "
                f"does not match current {key}. "
                "Delete the checkpoint only if "
                "you intentionally want a fresh run."
            )

    saved_keys = (
        checkpoint["protein_keys"]
        .astype(str)
        .tolist()
    )

    if saved_keys != list(protein_keys):
        raise ValueError(
            "Existing checkpoint protein order "
            "does not match current inventory"
        )

    for key, expected in (
        (
            "chunk_protein_index",
            chunk_protein_index,
        ),
        (
            "chunk_start",
            chunk_start,
        ),
        (
            "chunk_end",
            chunk_end,
        ),
    ):
        if not np.array_equal(
            checkpoint[key],
            expected,
        ):
            raise ValueError(
                "Existing checkpoint chunk layout "
                "does not match current input"
            )

    return {
        "chunk_embeddings":
            checkpoint[
                "chunk_embeddings"
            ].copy(),
        "chunk_completed":
            checkpoint[
                "chunk_completed"
            ].copy(),
        "protein_embeddings":
            checkpoint[
                "protein_embeddings"
            ].copy(),
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=sorted(MODEL_CONFIGS),
        default="35m",
        help="ESM-2 size; default preserves the frozen 35M baseline.",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=100,
    )

    args = parser.parse_args()
    configure_model(args.model)

    if args.batch_size < 1:
        raise ValueError(
            "--batch-size must be >= 1"
        )

    if args.checkpoint_every < 1:
        raise ValueError(
            "--checkpoint-every must be >= 1"
        )

    for path in (
        PROTEIN_FASTA,
        PROTEIN_INVENTORY,
    ):
        if not path.exists():
            raise FileNotFoundError(path)

    inventory, sequences = (
        read_proteins()
    )

    (
        chunk_sequences,
        chunk_protein_index,
        chunk_start,
        chunk_end,
    ) = build_chunks(sequences)

    n_proteins = len(inventory)
    n_chunks = len(chunk_sequences)

    protein_keys = (
        inventory["protein_key"]
        .astype(str)
        .tolist()
    )

    protein_lengths = np.asarray(
        [len(sequence) for sequence in sequences],
        dtype=np.int32,
    )

    fasta_hash = sha256_file(
        PROTEIN_FASTA
    )

    inventory_hash = sha256_file(
        PROTEIN_INVENTORY
    )

    device = choose_device()

    print(
        f"Loading {MODEL_NAME}..."
    )

    tokenizer = (
        AutoTokenizer.from_pretrained(
            MODEL_NAME,
            revision=MODEL_REVISION,
        )
    )

    model = AutoModel.from_pretrained(
        MODEL_NAME,
        revision=MODEL_REVISION,
    )

    if int(
        model.config.hidden_size
    ) != EXPECTED_DIM:
        raise ValueError(
            "Unexpected ESM embedding dimension: "
            f"{model.config.hidden_size}"
        )

    model_commit = str(
        getattr(
            model.config,
            "_commit_hash",
            "",
        )
        or ""
    )

    model.eval()
    model.to(device)

    checkpoint = load_checkpoint(
        model_commit,
        fasta_hash,
        inventory_hash,
        protein_keys,
        chunk_protein_index,
        chunk_start,
        chunk_end,
    )

    if checkpoint is None:
        chunk_embeddings = np.full(
            (n_chunks, EXPECTED_DIM),
            np.nan,
            dtype=np.float32,
        )

        chunk_completed = np.zeros(
            n_chunks,
            dtype=bool,
        )

        protein_embeddings = np.full(
            (
                n_proteins,
                EXPECTED_DIM,
            ),
            np.nan,
            dtype=np.float32,
        )
    else:
        chunk_embeddings = checkpoint[
            "chunk_embeddings"
        ]

        chunk_completed = checkpoint[
            "chunk_completed"
        ]

        protein_embeddings = checkpoint[
            "protein_embeddings"
        ]

    completed_before = int(
        chunk_completed.sum()
    )

    print(
        f"Device: {device}"
    )
    print(
        f"Proteins: {n_proteins}"
    )
    print(
        f"Chunks: {n_chunks}"
    )
    print(
        f"Embedding dimension: "
        f"{EXPECTED_DIM}"
    )

    if completed_before:
        print(
            f"Resuming: {completed_before}/"
            f"{n_chunks} chunks already complete"
        )

    pending = np.flatnonzero(
        ~chunk_completed
    ).tolist()

    batch_size = args.batch_size
    processed_since_checkpoint = 0
    position = 0

    while position < len(pending):
        batch_indices = pending[
            position :
            position + batch_size
        ]

        batch_sequences = [
            chunk_sequences[index]
            for index in batch_indices
        ]

        try:
            embeddings = embed_batch(
                model,
                tokenizer,
                batch_sequences,
                device,
            )

        except RuntimeError as error:
            message = str(error).lower()

            is_memory_error = (
                "out of memory" in message
                or "mps backend out of memory"
                in message
            )

            if (
                not is_memory_error
                or batch_size == 1
            ):
                raise

            batch_size = max(
                1,
                batch_size // 2,
            )

            clear_device_cache(device)

            print(
                "Memory limit reached; "
                f"reducing batch size to "
                f"{batch_size}"
            )

            continue

        for row_index, embedding in zip(
            batch_indices,
            embeddings,
        ):
            chunk_embeddings[
                row_index
            ] = embedding

            chunk_completed[
                row_index
            ] = True

        position += len(batch_indices)
        processed_since_checkpoint += (
            len(batch_indices)
        )

        completed_now = int(
            chunk_completed.sum()
        )

        if (
            processed_since_checkpoint
            >= args.checkpoint_every
        ):
            save_state(
                model_commit,
                fasta_hash,
                inventory_hash,
                protein_keys,
                protein_lengths,
                chunk_embeddings,
                chunk_completed,
                chunk_protein_index,
                chunk_start,
                chunk_end,
                protein_embeddings,
            )

            print(
                f"Embedded chunks: "
                f"{completed_now}/{n_chunks}"
            )

            processed_since_checkpoint = 0

    if not np.all(chunk_completed):
        raise RuntimeError(
            "Embedding run ended with "
            "unfinished chunks"
        )

    protein_embeddings = (
        build_protein_embeddings(
            chunk_embeddings,
            chunk_protein_index,
            chunk_start,
            chunk_end,
            n_proteins,
        )
    )

    if not np.isfinite(
        protein_embeddings
    ).all():
        raise ValueError(
            "Non-finite values found in "
            "protein embeddings"
        )

    save_state(
        model_commit,
        fasta_hash,
        inventory_hash,
        protein_keys,
        protein_lengths,
        chunk_embeddings,
        chunk_completed,
        chunk_protein_index,
        chunk_start,
        chunk_end,
        protein_embeddings,
    )

    chunk_counts = np.bincount(
        chunk_protein_index,
        minlength=n_proteins,
    )

    index = pd.DataFrame(
        {
            "embedding_row":
                np.arange(n_proteins),
            "protein_key":
                protein_keys,
            "genbank_accession":
                inventory[
                    "genbank_accession"
                ].astype(str),
            "aa_length":
                protein_lengths,
            "n_chunks":
                chunk_counts,
        }
    )

    atomic_write_csv(
        index,
        OUTPUT_INDEX,
    )

    run_metadata = pd.DataFrame(
        [
            {
                "model_name":
                    MODEL_NAME,
                "model_revision":
                    MODEL_REVISION,
                "model_commit":
                    model_commit,
                "embedding_dimension":
                    EXPECTED_DIM,
                "max_residues_per_chunk":
                    MAX_RESIDUES,
                "n_proteins":
                    n_proteins,
                "n_chunks":
                    n_chunks,
                "device":
                    str(device),
                "torch_version":
                    torch.__version__,
                "transformers_version":
                    transformers_version,
                "fasta_sha256":
                    fasta_hash,
                "inventory_sha256":
                    inventory_hash,
            }
        ]
    )

    atomic_write_csv(
        run_metadata,
        OUTPUT_RUN,
    )

    long_proteins = int(
        (chunk_counts > 1).sum()
    )

    print()
    print("ESM-2 embeddings complete.")
    print(
        f"Proteins embedded: "
        f"{n_proteins}"
    )
    print(
        f"Long proteins chunked: "
        f"{long_proteins}"
    )
    print(
        f"Total chunks embedded: "
        f"{n_chunks}"
    )
    print(
        f"Protein embedding shape: "
        f"{protein_embeddings.shape}"
    )
    print(
        "Saved: "
        f"{OUTPUT.relative_to(PROJECT)}"
    )
    print(
        "Saved: "
        f"{OUTPUT_INDEX.relative_to(PROJECT)}"
    )
    print(
        "Saved: "
        f"{OUTPUT_RUN.relative_to(PROJECT)}"
    )


if __name__ == "__main__":
    main()
