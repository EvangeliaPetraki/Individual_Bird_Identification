"""Plot call-by-call cosine similarity for training and validation."""

import argparse
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from model import Resnet18_Classifier
from prepare_dataset import BirdDataset, PROJECT_DIR, VOCALIZATION
from preprocessor import PasserinePreprocessor


# This function is useful because normally PyTorch tries to combine samples into batched tensors automatically. This function overrides this behavir telling it to preserve access to each sample's data and metadata
def keep_samples(samples):
    """Preserve each call's tensor and metadata."""
    return samples


def extract_embeddings(model, dataset, device):
    # Extract embeddings without augmentation or weight updates.
    dataset.bypass_augmentations = True

    loader = DataLoader(
        dataset,
        batch_size=8,
        shuffle=False,
        num_workers=0,
        collate_fn=keep_samples, # this parameter accepts the batch-building function. This function can stack, pad, reorganize or combine samples, depending on the task and the data
    )

    vectors = [] #-> the embeddings produced by the model
    records = [] #-> the sample ids and the individual ids of the birds 

    model.eval() # we switch the model to evaluation model. THis changes the behaviour of layers such as dropout and batch normalization to use their evaluation behavior. Reduces memory use.

    with torch.no_grad(): #-> disables gradient tracking because we extract features, not training

        for samples in loader:
            inputs = torch.stack([s.data for s in samples]).to(device) # for each batch, this takes every sample's tensor, stacks the tensors into one batch sensor and moves it to device 

            embeddings, _ = model(inputs) # runs the batch through the model. The model returns 2 outputs: the code keeps the embeddings and ignores the second output using _

            vectors.append(embeddings.cpu().numpy()) # moves the embeddins to cpu memory, converts them into a numpy array and adds the whole batch array to vectors.

            records.extend( #creates one dictionary per sample and adds those dictionaries to records. records.extend adds each individual dictionary while records.append would add one batch array
                {
                    "example_id": s.clip_id,
                    "individual_id": s.individual_id,
                }
                for s in samples
            )

    return np.concatenate(vectors), pd.DataFrame(records) #returns 2 objects: One array containing all embeddings and a table with all the rows corresponding to all IDs. 


def save_matrix(embeddings, metadata, split, output_dir):
    # Order calls by bird, compute similarities, and save the heatmap.
    
    # Natural ordering: DL_C2 precedes DL_C10.
    metadata["bird_number"] = (
        metadata["individual_id"].str.extract(r"(\d+)$")[0].astype(int)
    )
    order = metadata.sort_values(
        ["bird_number", "example_id"]
    ).index.to_numpy()

    metadata = metadata.loc[order].reset_index(drop=True)
    embeddings = embeddings[order]

    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    if not np.isfinite(embeddings).all() or np.any(norms == 0):
        raise ValueError("Embeddings contain invalid or zero-length vectors.")

    # Cosine similarity is the dot product of unit-length vectors.
    unit_vectors = embeddings / norms
    similarity = np.clip(unit_vectors @ unit_vectors.T, -1, 1)

    ids = metadata["individual_id"].to_numpy()

    # Rank other calls by similarity, excluding self-matches.
    scores = similarity.copy()
    np.fill_diagonal(scores, -np.inf)

    k = min(5, len(ids) - 1)
    if k < 1:
        raise ValueError("Retrieval requires at least two calls.")

    # Stable sorting gives repeatable ordering when scores are exactly tied.
    neighbors = np.argsort(-scores, axis=1, kind="stable")[:, :k]

    call_ids = metadata["example_id"].to_numpy()
    matches = ids[neighbors] == ids[:, None]

    # One row per query call, including its nearest match.
    retrieval = pd.DataFrame({
        "example_id": call_ids,
        "individual_id": ids,
        "nearest_call": call_ids[neighbors[:, 0]],
        "nearest_bird": ids[neighbors[:, 0]],
        "nearest_similarity": scores[
            np.arange(len(ids)), neighbors[:, 0]
        ],
        "top1_correct": matches[:, 0],
        "precision_at_k": matches.mean(axis=1),
        "hit_at_k": matches.any(axis=1),
    })

    # Save the full ranking of the top k neighbors for inspection.
    ranked_matches = pd.DataFrame({
        "example_id": np.repeat(call_ids, k),
        "individual_id": np.repeat(ids, k),
        "rank": np.tile(np.arange(1, k + 1), len(ids)),
        "neighbor_call": call_ids[neighbors].ravel(),
        "neighbor_bird": ids[neighbors].ravel(),
        "similarity": np.take_along_axis(
            scores, neighbors, axis=1
        ).ravel(),
        "same_bird": matches.ravel(),
    })

    # Give each bird equal weight in the macro-average.
    per_bird = retrieval.groupby("individual_id").agg(
        n_calls=("example_id", "size"),
        top1_accuracy=("top1_correct", "mean"),
        precision_at_k=("precision_at_k", "mean"),
        hit_at_k=("hit_at_k", "mean"),
    )

    summary = pd.DataFrame([{
        "split": split,
        "k": k,
        "n_calls": len(ids),
        "top1_accuracy": retrieval["top1_correct"].mean(),
        "macro_top1_accuracy": per_bird["top1_accuracy"].mean(),
        "precision_at_k": retrieval["precision_at_k"].mean(),
        "hit_at_k": retrieval["hit_at_k"].mean(),
    }])

    retrieval.to_csv(
        output_dir / f"{split}_retrieval.csv", index=False
    )
    ranked_matches.to_csv(
        output_dir / f"{split}_nearest_neighbors.csv", index=False
    )
    per_bird.to_csv(
        output_dir / f"{split}_retrieval_by_bird.csv"
    )
    summary.to_csv(
        output_dir / f"{split}_retrieval_summary.csv", index=False
    )

    print(f"\n{split} retrieval:")
    print(f"Top-1 accuracy: {summary.iloc[0]['top1_accuracy']:.1%}")
    print(
        "Average top-1 accuracy across birds: "
        f"{summary.iloc[0]['macro_top1_accuracy']:.1%}"
    )
    print(f"Precision@{k}: {summary.iloc[0]['precision_at_k']:.1%}")
    print(f"Hit@{k}: {summary.iloc[0]['hit_at_k']:.1%}")
    # Find each bird's block boundaries and label position.
    starts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1]
    ends = np.r_[starts[1:], len(ids)]
    centers = (starts + ends - 1) / 2

    fig, ax = plt.subplots(figsize=(14, 12))
    image = ax.imshow(
        similarity,
        cmap="viridis",
        vmin=-1,
        vmax=1,
        interpolation="nearest",
    )

    # Label bird groups rather than hundreds of individual call IDs.
    ax.set_xticks(centers)
    ax.set_yticks(centers)
    ax.set_xticklabels(ids[starts], rotation=90, fontsize=7)
    ax.set_yticklabels(ids[starts], fontsize=7)

    for boundary in starts[1:] - 0.5:
        ax.axhline(boundary, color="white", linewidth=0.3, alpha=0.6)
        ax.axvline(boundary, color="white", linewidth=0.3, alpha=0.6)

    ax.set_title(
        f"{split.capitalize()}: call-by-call cosine similarity\n"
        f"{len(ids)} calls, {len(starts)} birds"
    )
    ax.set_xlabel("Calls grouped by individual")
    ax.set_ylabel("Calls grouped by individual")
    fig.colorbar(image, ax=ax, label="Cosine similarity")
    fig.tight_layout()

    fig.savefig(output_dir / f"{split}_similarity.png", dpi=300)
    plt.close(fig)

    # Matrix rows and columns follow the saved metadata order.
    metadata.drop(columns="bird_number").to_csv(
        output_dir / f"{split}_call_order.csv", index=False
    )
    np.save(output_dir / f"{split}_embeddings.npy", embeddings)

    call_ids = metadata["example_id"].to_numpy()
    pd.DataFrame(
        similarity, index=call_ids, columns=call_ids
    ).to_csv(output_dir / f"{split}_similarity.csv")

    # Exclude self-comparisons: the diagonal is always approximately 1.
    pairs = np.triu(np.ones(similarity.shape, dtype=bool), k=1)
    same_bird = ids[:, None] == ids[None, :]

    within = similarity[pairs & same_bird]
    between = similarity[pairs & ~same_bird]

    print(f"\n{split}: {len(ids)} calls")
    if within.size:
        print(f"Mean same-bird similarity: {within.mean():.4f}")
    if between.size:
        print(f"Mean different-bird similarity: {between.mean():.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ovenbird-checkpoint",
        type=Path,
        required=True,
        help="Path to the authors' trained Ovenbird weights.",
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()

    checkpoint = torch.load(
        args.checkpoint, map_location="cpu", weights_only=True
    )
    settings = checkpoint["settings"]

    if settings["vocalization"] != VOCALIZATION:
        raise ValueError("Checkpoint and vocalization setting do not match.")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    model = Resnet18_Classifier(num_classes=settings["num_classes"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)

    # timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    # output_dir = args.checkpoint.parent / f"similarity_{timestamp}"
    # output_dir.mkdir(parents=True, exist_ok=False)

    # # Use the same preprocessing configuration as during training.
    # preprocessor = PasserinePreprocessor()

    # for split in ("train", "validation"):
    #     dataset = BirdDataset(
    #         PROJECT_DIR / "Data" / "Splits" / VOCALIZATION / f"{split}.csv",
    #         preprocessor=preprocessor,
    #     )
    #     embeddings, metadata = extract_embeddings(model, dataset, device)
    #     save_matrix(embeddings, metadata, split, output_dir)

    # print(f"\nSaved results to: {output_dir}")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_dir = args.checkpoint.parent / f"similarity_comparison_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=False)

    preprocessor = PasserinePreprocessor()

    # Both models receive the same datasets and preprocessing.
    datasets = {
        split: BirdDataset(
            PROJECT_DIR / "Data" / "Splits" / VOCALIZATION / f"{split}.csv",
            preprocessor=preprocessor,
        )
        for split in ("train", "validation")
    }

    # for stage in ("before_training", "after_training"):
    #     torch.manual_seed(42)

    #     # Starts with ImageNet weights.
    #     model = Resnet18_Classifier(
    #         num_classes=settings["num_classes"]
    #     )

    #     # Only the after-training model receives your fine-tuned weights.
    #     if stage == "after_training":
    #         model.load_state_dict(checkpoint["model_state_dict"])

    #     model.to(device)

    #     stage_dir = output_dir / stage
    #     stage_dir.mkdir()

    #     print(f"\n=== {stage} ===")

    #     for split, dataset in datasets.items():
    #         embeddings, metadata = extract_embeddings(model, dataset, device)
    #         save_matrix(embeddings, metadata, split, stage_dir)

    #     del model

    for stage in ("before_training", "after_training", "ovenbird"):
        torch.manual_seed(42)

        if stage == "ovenbird":
            # The authors' saved classifier was trained with 234 classes.
            # We recreate that head so all checkpoint dimensions match.
            model = Resnet18_Classifier(num_classes=234)

            ovenbird_weights = torch.load(
                args.ovenbird_checkpoint,
                map_location="cpu",
                weights_only=True,
            )
            model.load_state_dict(ovenbird_weights)

        else:
            # ImageNet initialization, with your training-class head.
            model = Resnet18_Classifier(
                num_classes=settings["num_classes"]
            )

            if stage == "after_training":
                model.load_state_dict(checkpoint["model_state_dict"])

        model.to(device)

        stage_dir = output_dir / stage
        stage_dir.mkdir()

        print(f"\n=== {stage} ===")

        for split, dataset in datasets.items():
            embeddings, metadata = extract_embeddings(model, dataset, device)
            save_matrix(embeddings, metadata, split, stage_dir)

        del model

    print(f"\nSaved comparison to: {output_dir}")

    # print(f"\nSaved comparison to: {output_dir}")

if __name__ == "__main__":
    main()