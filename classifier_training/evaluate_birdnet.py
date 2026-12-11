import argparse
import json
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

import numpy as np
import pandas as pd
from sklearn.cluster import HDBSCAN
from sklearn.metrics import (
    adjusted_rand_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import normalize

from birdnet_dataset import BirdNETAudioDataset
from birdnet_model import load_birdnet, build_individual_model
from pipeline_config import PROJECT_DIR, VOCALIZATION


# Keep these identical for the raw and adapted representations.
BATCH_SIZE = 8

CLUSTERING_SETTINGS = {
    "min_cluster_size": 3, #smallest permitted cluster - each cluster must have 3 calls or more
    "min_samples": 2, # how hdbscan judges local density. Increasing it makes clustering more conservative often increasing noise. 
    "metric": "euclidean", #how distance between embedding vectors is measured - here vectors are first normalized to unit length so distances reflect direction rather than vector magnitude. For normalized vectors Euclidean distance and cosine similarity are related as: (Euclidean distance)^2 = 2*(1-cosine similarity). Thus, higher cosine similarity means smaller euclidean distance. However we might have different results if we switch the metric to cosine. 
    "algorithm": "brute", #how distances are computed. This selects direct distance calculations rather than a tree-based search. In the brute algorith direct calculations are used while in the tree-based search points are organized spatially so that some comparisons are avoided. 
}

def save_similarity_heatmap(vectors, results, output_dir):
    """Save cosine similarities and a heatmap grouped by bird."""

    # Sort birds naturally: DL_C2 before DL_C10.
    order = (
        results.assign(
            bird_number=results["individual_id"]
            .str.extract(r"(\d+)$")[0]
            .astype(int)
        )
        .sort_values(["bird_number", "example_id"])
        .index.to_numpy()
    )

    # Reorder local copies without changing the saved embedding order.
    ordered_rows = results.loc[order].reset_index(drop=True)
    ordered_vectors = vectors[order]

    # Unit vectors give cosine similarities through dot products.
    similarity = np.clip(
        ordered_vectors @ ordered_vectors.T,
        -1.0,
        1.0,
    )

    call_ids = ordered_rows["example_id"].to_numpy()
    bird_ids = ordered_rows["individual_id"].to_numpy()

    # Save the matrix with call IDs labeling both axes.
    pd.DataFrame(
        similarity,
        index=call_ids,
        columns=call_ids,
    ).to_csv(output_dir / "cosine_similarity_matrix.csv")

    # Find the first and last row belonging to each bird.
    starts = np.r_[
        0,
        np.flatnonzero(bird_ids[1:] != bird_ids[:-1]) + 1,
    ]
    ends = np.r_[starts[1:], len(bird_ids)]
    centers = (starts + ends - 1) / 2

    fig, ax = plt.subplots(figsize=(13, 11))

    image = ax.imshow(
        similarity,
        cmap="viridis",
        vmin=-1,
        vmax=1,
        interpolation="nearest",
    )

    # Label groups of calls instead of every individual call.
    ax.set_xticks(centers)
    ax.set_yticks(centers)

    ax.set_xticklabels(
        bird_ids[starts],
        rotation=90,
        fontsize=8,
    )
    ax.set_yticklabels(bird_ids[starts], fontsize=8)

    # Mark boundaries between birds.
    for boundary in starts[1:] - 0.5:
        ax.axhline(boundary, color="white", linewidth=0.4)
        ax.axvline(boundary, color="white", linewidth=0.4)

    ax.set_title(
        f"{output_dir.name.capitalize()} BirdNET: cosine similarity\n"
        f"{len(bird_ids)} calls, {len(starts)} birds"
    )
    ax.set_xlabel("Calls grouped by individual")
    ax.set_ylabel("Calls grouped by individual")

    fig.colorbar(image, ax=ax, label="Cosine similarity")
    fig.tight_layout()

    fig.savefig(
        output_dir / "cosine_similarity_heatmap.png",
        dpi=200,
    )
    plt.close(fig)

def extract_embeddings(embedder, source):
    """Extract one embedding per manifest row without shuffling."""

    batches = []

    for start in range(0, len(source), BATCH_SIZE):
        stop = min(start + BATCH_SIZE, len(source))

        # Read waveforms in exactly the same order as the manifest.
        waveforms = np.stack(
            [source[index][0] for index in range(start, stop)]
        )

        # Inference does not update weights or BatchNorm statistics.
        embeddings = embedder(
            waveforms,
            training=False,
        ).numpy()

        batches.append(embeddings)

    embeddings = np.concatenate(batches, axis=0)

    if embeddings.ndim != 2 or len(embeddings) != len(source):
        raise ValueError("Unexpected embedding shape.")

    if not np.isfinite(embeddings).all():
        raise ValueError("Non-finite embeddings detected.")

    if np.any(np.linalg.norm(embeddings, axis=1) == 0):
        raise ValueError("Zero-length embeddings detected.")

    return embeddings


def evaluate_verification(vectors, rows, output_dir):
    """Measure whether cosine similarity separates bird identities."""

    # Each unordered pair appears once; self-pairs are excluded.
    left, right = np.triu_indices(len(rows), k=1)

    recordings = rows["recording"].to_numpy()
    starts = rows["start_seconds"].to_numpy(dtype=float)
    ends = rows["end_seconds"].to_numpy(dtype=float)

    # Exclude pairs sharing actual recorded audio.
    overlap = (
        (recordings[left] == recordings[right])
        & (starts[left] < ends[right])
        & (starts[right] < ends[left])
    )

    excluded_overlap = int(overlap.sum())

    left = left[~overlap]
    right = right[~overlap]

    bird_ids = rows["individual_id"].to_numpy()

    targets = (
        bird_ids[left] == bird_ids[right]
    ).astype(np.int32)

    if np.unique(targets).size != 2:
        raise ValueError(
            "Verification needs same-bird and different-bird pairs."
        )

    # vectors are already L2-normalized.
    scores = np.sum(vectors[left] * vectors[right], axis=1)
    scores = np.clip(scores, -1.0, 1.0)

    auc = float(roc_auc_score(targets, scores))

    fpr, tpr, thresholds = roc_curve(
        targets,
        scores,
        drop_intermediate=False,
    )

    fnr = 1.0 - tpr

    # Interpolate where false acceptance equals false rejection.
    difference = fpr - fnr
    right_index = np.flatnonzero(difference >= 0)[0]

    if difference[right_index] == 0:
        eer = float(fpr[right_index])
    else:
        left_index = right_index - 1

        weight = -difference[left_index] / (
            difference[right_index] - difference[left_index]
        )

        eer = float(
            fpr[left_index]
            + weight * (fpr[right_index] - fpr[left_index])
        )

    pd.DataFrame({
        "threshold": thresholds,
        "false_acceptance_rate": fpr,
        "true_acceptance_rate": tpr,
        "false_rejection_rate": fnr,
    }).to_csv(
        output_dir / "verification_roc.csv",
        index=False,
    )

    return {
        "roc_auc": auc,
        "eer": eer,
        "eer_method": "linear_interpolation_of_roc",
        "n_pairs": int(len(targets)),
        "n_same_bird_pairs": int(targets.sum()),
        "n_different_bird_pairs": int((targets == 0).sum()),
        "n_excluded_overlapping_pairs": excluded_overlap,
    }


def evaluate_representation(embeddings, source, output_dir):
    """Evaluate and save one representation."""

    output_dir.mkdir(parents=True, exist_ok=False)

    # Preserve all metadata in the same order as the embedding rows.
    results = source.examples.copy().reset_index(drop=True)

    # These are the actual recorded intervals used by our audio loader.
    results["audio_start"] = results["start_seconds"].astype(float)
    results["audio_end"] = results["end_seconds"].astype(float)

    vectors = normalize(embeddings.astype(np.float64))

    save_similarity_heatmap(vectors, results, output_dir)

    verification = evaluate_verification(
        vectors,
        results,
        output_dir,
    )

    # Ground-truth identities are not supplied to the clusterer.
    clusterer = HDBSCAN(**CLUSTERING_SETTINGS)
    labels = clusterer.fit_predict(vectors)

    results["cluster"] = labels
    results["membership_strength"] = clusterer.probabilities_

    true_ids = results["individual_id"].to_numpy()
    assigned = labels >= 0
    n_clusters = int(np.unique(labels[assigned]).size)

    ari_assigned = None

    if (
        assigned.sum() >= 2
        and np.unique(true_ids[assigned]).size >= 2
        and n_clusters >= 2
    ):
        ari_assigned = float(
            adjusted_rand_score(
                true_ids[assigned],
                labels[assigned],
            )
        )

    metrics = {
        "n_calls": int(len(results)),
        "n_individuals": int(results["individual_id"].nunique()),
        "embedding_dimension": int(embeddings.shape[1]),
        "n_clusters": n_clusters,
        "noise_fraction": float((~assigned).mean()),
        "ari_all": float(adjusted_rand_score(true_ids, labels)),
        "ari_assigned": ari_assigned,
        "clustering": CLUSTERING_SETTINGS,
        "verification": verification,
    }

    # Embedding row i corresponds to results.csv row i.
    np.save(output_dir / "embeddings.npy", embeddings)
    results.to_csv(output_dir / "results.csv", index=False)

    pd.crosstab(
        results["individual_id"],
        results["cluster"],
    ).to_csv(output_dir / "bird_by_cluster.csv")

    with (output_dir / "metrics.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(metrics, file, indent=2)

    return metrics


def main():
    parser = argparse.ArgumentParser()

    # Supply the folder containing settings.json and the saved weights.
    parser.add_argument("--run", type=Path, required=True)

    parser.add_argument(
        "--split",
        choices=["train", "validation", "test"],
        default="validation",
    )

    # Allows evaluation of best, final, or warm-up weights.
    parser.add_argument(
        "--weights",
        default="best.weights.h5",
    )

    args = parser.parse_args()

    run_dir = args.run.resolve()
    weights_path = run_dir / args.weights

    with (run_dir / "settings.json").open(
        encoding="utf-8"
    ) as file:
        settings = json.load(file)

    if settings["vocalization"] != VOCALIZATION:
        raise ValueError("Run and configured vocalization do not match.")

    if not weights_path.is_file():
        raise FileNotFoundError(weights_path)

    # Use the same audio policy as training.
    if settings["audio_policy"] != "annotation_only_right_zero_padding":
        raise ValueError("Unsupported audio preprocessing policy.")

    # Load the original pretrained backbone.
    birdnet = load_birdnet()

    expected_input = (None, settings["input_samples"])

    if birdnet.input_shape != expected_input:
        raise ValueError(
            f"Model input is {birdnet.input_shape}; "
            f"run expects {expected_input}."
        )

    # Verify that this model expects the run's sample rate.
    mel_layers = [
        layer
        for layer in birdnet.layers
        if layer.__class__.__name__ == "MelSpecLayerSimple"
    ]

    sample_rates = {
        int(layer.sample_rate)
        for layer in mel_layers
    }

    if sample_rates != {settings["sample_rate"]}:
        raise ValueError(
            "Model and saved audio sample rates do not match."
        )

    # Rebuild the same architecture used when saving the weights.
    training_model, embedder = build_individual_model(
        birdnet,
        num_classes=settings["num_classes"],
        embedding_layer_name=settings["embedding_layer"],
    )

    source = BirdNETAudioDataset(
        PROJECT_DIR
        / "Data"
        / "Splits"
        / VOCALIZATION
        / f"{args.split}.csv",
        sample_rate=settings["sample_rate"],
        input_samples=settings["input_samples"],
    )

    if source.split != args.split:
        raise ValueError("Manifest split does not match the request.")

    training_ids = set(settings["class_mapping"])
    evaluation_ids = set(source.examples["individual_id"])

    if args.split != "train" and training_ids & evaluation_ids:
        raise ValueError("Held-out birds overlap training identities.")

    if args.split == "train" and not evaluation_ids.issubset(training_ids):
        raise ValueError("Training manifest contains unexpected birds.")

    # Extract the baseline BEFORE loading adapted weights.
    print("Extracting raw pretrained BirdNET embeddings...")
    raw_embeddings = extract_embeddings(embedder, source)

    # Load the full training model's weights.
    # The shared embedder now contains the adapted backbone weights too.
    training_model.load_weights(str(weights_path))

    print("Extracting saved-checkpoint BirdNET embeddings...")
    adapted_embeddings = extract_embeddings(embedder, source)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    output_dir = run_dir / f"evaluation_{args.split}_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=False)

    # Record which settings and weights this evaluation used.
    evaluation_settings = {
        "run": str(run_dir),
        "weights": str(weights_path.resolve()),
        "split": args.split,
        "batch_size": BATCH_SIZE,
        "clustering": CLUSTERING_SETTINGS,
        "training_settings": settings,
    }

    with (output_dir / "evaluation_settings.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(evaluation_settings, file, indent=2)

    summaries = []

    for name, embeddings in [
        ("raw", raw_embeddings),
        ("adapted", adapted_embeddings),
    ]:
        metrics = evaluate_representation(
            embeddings,
            source,
            output_dir / name,
        )

        summaries.append({
            "representation": name,
            "roc_auc": metrics["verification"]["roc_auc"],
            "eer": metrics["verification"]["eer"],
            "ari_all": metrics["ari_all"],
            "ari_assigned": metrics["ari_assigned"],
            "noise_fraction": metrics["noise_fraction"],
            "n_clusters": metrics["n_clusters"],
        })

    comparison = pd.DataFrame(summaries)

    comparison.to_csv(
        output_dir / "comparison.csv",
        index=False,
    )

    print(comparison.to_string(index=False))
    print(f"\nEvaluation saved to: {output_dir}")


if __name__ == "__main__":
    main()