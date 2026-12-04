import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.cluster import HDBSCAN
from sklearn.metrics import adjusted_rand_score, roc_auc_score, roc_curve
from sklearn.preprocessing import normalize
from sklearn.decomposition import PCA
from torch.utils.data import DataLoader

from model import Resnet18_Classifier, BirdNETFeatureClassifier, PerchFeatureClassifier
from prepare_dataset import BirdDataset, BirdNETFeatureDataset, PerchFeatureDataset
from preprocessor import PasserinePreprocessor
from pipeline_config import PROJECT_DIR, VOCALIZATION

import matplotlib
matplotlib.use("Agg") # This uses a non-interactive backend, so plots can be saved without a display.
import matplotlib.pyplot as plt

def keep_samples(samples):
    return samples

def save_embedding_map(embeddings, results, output_dir, split):
    # Unit-length vectors make the display focus on embedding direction.
    coordinates = PCA(n_components=2, svd_solver="full").fit_transform(
        normalize(embeddings, norm="l2")
    )

    results["plot_pc1"] = coordinates[:, 0]
    results["plot_pc2"] = coordinates[:, 1]

    fig, axes = plt.subplots(
        1, 2, figsize=(16, 7),
        sharex=True, sharey=True,
        constrained_layout=True,
    )

    for ax, column, title in [
        (axes[0], "individual_id", "Bird identity"),
        (axes[1], "cluster", "HDBSCAN cluster"),
    ]:
        values = sorted(results[column].unique())
        colors = plt.get_cmap("turbo", max(len(values), 2))

        for index, value in enumerate(values):
            mask = results[column].eq(value).to_numpy()
            is_noise = column == "cluster" and value == -1

            ax.scatter(
                coordinates[mask, 0],
                coordinates[mask, 1],
                s=18,
                alpha=0.7,
                color="lightgray" if is_noise else colors(index),
                label="Noise" if is_noise else str(value),
                edgecolors="none",
            )

        ax.set_title(title)
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        if len(values) <= 25:
            ax.legend(fontsize=7, ncol=2)

    fig.suptitle(
        f"{split.capitalize()} calls — PCA display\n"
        "HDBSCAN uses cosine distance in the full embedding space"
    )
    fig.savefig(output_dir / "embedding_map.png", dpi=180)
    plt.close(fig)

def evaluate_verification(embeddings, results, output_dir, split):
    
    # Dot products of unit-length vectors are cosine similarities.
    vectors = normalize(embeddings.astype(np.float64), norm="l2")

    bird_ids = results["individual_id"].to_numpy()
    recordings = results["recording"].to_numpy()
    starts = results["audio_start"].to_numpy(dtype=float)
    ends = results["audio_end"].to_numpy(dtype=float)

    score_batches = []
    target_batches = []
    excluded_overlap = 0

    # Compare each unordered pair once: no self-pairs or reversed duplicates.
    for i in range(len(vectors) - 1):
        candidates = np.arange(i + 1, len(vectors))

        overlap = (
            (recordings[candidates] == recordings[i])
            & (starts[candidates] < ends[i])
            & (ends[candidates] > starts[i])
        )
        excluded_overlap += int(overlap.sum())
        candidates = candidates[~overlap]

        if candidates.size == 0:
            continue

        score_batches.append(vectors[candidates] @ vectors[i])
        target_batches.append(bird_ids[candidates] == bird_ids[i])

    if not score_batches:
        raise ValueError("No eligible verification pairs remain.")

    scores = np.concatenate(score_batches)
    targets = np.concatenate(target_batches).astype(int)

    if np.unique(targets).size != 2:
        raise ValueError(
            "Verification requires both same-bird and different-bird pairs."
        )

    fpr, tpr, thresholds = roc_curve(
        targets, scores, pos_label=1, drop_intermediate=False
    )
    fnr = 1.0 - tpr
    auc_value = float(roc_auc_score(targets, scores))

    # Interpolate where false acceptance equals false rejection.
    difference = fpr - fnr
    right = np.flatnonzero(difference >= 0)[0]

    if difference[right] == 0:
        eer = float(fpr[right])
    else:
        left = right - 1
        weight = -difference[left] / (
            difference[right] - difference[left]
        )
        eer = float(
            fpr[left] + weight * (fpr[right] - fpr[left])
        )

    pd.DataFrame({
        "threshold": thresholds,
        "false_acceptance_rate": fpr,
        "true_acceptance_rate": tpr,
        "false_rejection_rate": fnr,
    }).to_csv(output_dir / "verification_roc.csv", index=False)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(fpr, tpr, label=f"ROC-AUC = {auc_value:.3f}")
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.scatter(
        [eer], [1.0 - eer],
        label=f"Interpolated EER = {eer:.2%}",
        zorder=3,
    )
    ax.set(
        xlabel="False acceptance rate",
        ylabel="True acceptance rate",
        title=f"{split.capitalize()} pairwise bird verification",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(output_dir / "verification_roc.png", dpi=180)
    plt.close(fig)

    return {
        "protocol": "all_unique_nonoverlapping_pairs",
        "score": "cosine_similarity",
        "eer_method": "linear_interpolation_of_roc",
        "eer": eer,
        "roc_auc": auc_value,
        "n_pairs": int(len(targets)),
        "n_same_bird_pairs": int(targets.sum()),
        "n_different_bird_pairs": int((targets == 0).sum()),
        "n_excluded_overlapping_pairs": excluded_overlap,
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=["train", "validation"], default= "validation",)
    args = parser.parse_args()


    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # Load the checkpoint created by our training script.
    # Loading onto CPU first avoids unnecessarily filling GPU memory.

    checkpoint = torch.load(
        args.checkpoint,
        map_location = "cpu",
        weights_only=True,
    )

    settings = checkpoint["settings"]
    if settings["vocalization"] != VOCALIZATION:
        raise ValueError("Checkpoint and selected vocalization do not match")

    # model = Resnet18_Classifier(
    #     num_classes=settings["num_classes"]
    # )

    # model = BirdNETFeatureClassifier(
    #     num_classes=settings["num_classes"],
    #     input_dim=1024,
    #     embedding_dim=128,
    # )

    model = PerchFeatureClassifier(
        num_classes = settings["num_classes"],
        input_dim=1536,
        embedding_dim = 128,
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)

    # Evaluation mode prevents BatchNorm statistics from changing.
    model.eval()

     # Use the same preprocessing settings used during training.
    # preprocessor = PasserinePreprocessor()

    # dataset = BirdDataset(
    #     PROJECT_DIR / "Data" / "Splits" / VOCALIZATION / f"{args.split}.csv",
    #     preprocessor= preprocessor,
    # )

    # dataset.bypass_augmentations = True

    # dataset = BirdNETFeatureDataset(
    #     manifest_path=(
    #         PROJECT_DIR
    #         / "Data"
    #         / "Splits"
    #         / VOCALIZATION
    #         / f"{args.split}.csv"
    #     ),
    #     embeddings_dir=(
    #         PROJECT_DIR / "Call Embeddings" / "birdnet_V2.4"
    #     ),
    # )

    dataset = PerchFeatureDataset(
            manifest_path=(
                PROJECT_DIR / "Data" / "Splits"
                / VOCALIZATION / f"{args.split}.csv"
            ),
            embeddings_dir=(
                PROJECT_DIR / "Call Embeddings" / "perch_v2_cpu"
            ),
            input_dim=1536,
        )

    # Ensure validation identities were not training identities.
    training_ids = set(settings["class_mapping"])
    validation_ids = set(dataset.examples["individual_id"])

    if args.split =="validation" and training_ids & validation_ids:
        raise ValueError("Training and validation individuals overlap.")

    if args.split =="train" and not validation_ids.issubset(training_ids):
        raise ValueError("Training manifest contains birds absent from checkpoint.")

    # Preserve manifest order so saved embeddings match their metadata rows.
    # loader = DataLoader(
    #     dataset,
    #     batch_size=8,
    #     shuffle=False,
    #     num_workers=0,
    #     collate_fn=keep_samples,
    # )

    # embedding_batches = []
    # records = []

    # # No gradients are needed: we are measuring, not updating the model.
    # with torch.no_grad(): 
    #     for batch_samples in loader: 
    #         inputs = torch.stack(
    #             [sample.data for sample in batch_samples]
    #         ).to(device)

    #         embeddings, _ = model(inputs)

    #         if not torch.isfinite(embeddings).all().item():
    #             raise ValueError("Non-finite embeddigns detected.")

    #         embedding_batches.append(embeddings.cpu().numpy())

    #         for sample in batch_samples:
    #             records.append({
    #                 "example_id": sample.clip_id,
    #                 "individual_id": sample.individual_id,
    #             })

    # # Each row represents one call, with 512 features.
    # embeddings = np.concatenate(embedding_batches, axis=0)
    # results = pd.DataFrame(records)

    # # Attach metadata without changing the embedding/result row order.
    # metadata = dataset.examples[
    #     ["example_id", "population", "vocalization_type", "recording"]
    # ].copy()

    # # Actual input windows used by BirdDataset, rather than annotation intervals.
    # metadata["audio_start"] = (
    #     dataset.clip_df.index.get_level_values("start_time").to_numpy()
    # )
    # metadata["audio_end"] = (
    #     dataset.clip_df.index.get_level_values("end_time").to_numpy()
    # )

    # results = results.merge(
    #     metadata,
    #     on="example_id",
    #     how="left",
    #     sort=False,
    #     validate="one_to_one",
    #     indicator=True,
    # )

    # Keep feature vectors in the same order as the manifest rows.
    loader = DataLoader(
        dataset,
        batch_size=8,
        shuffle=False,
        num_workers=0,
    )

    embedding_batches = []

    # Extract the learned 128-dimensional representation.
    with torch.no_grad():
        for features, _ in loader:
            features = features.to(device)

            embeddings, _ = model(features)

            if not torch.isfinite(embeddings).all().item():
                raise ValueError("Non-finite embeddings detected.")

            embedding_batches.append(embeddings.cpu().numpy())

    # Shape: [number_of_calls, 128].
    embeddings = np.concatenate(embedding_batches, axis=0)

    # shuffle=False means these rows match the embedding order.
    results = dataset.examples[
        [
            "example_id",
            "individual_id",
            "population",
            "vocalization_type",
            "recording",
        ]
    ].copy().reset_index(drop=True)

    # The cached BirdNET features were extracted from annotated intervals,
    # then padded as needed. Padding adds no extra recorded audio.
    # Use those intervals when excluding overlapping verification pairs.
    results["audio_start"] = dataset.examples[
        "start_seconds"
    ].to_numpy(dtype=float)

    results["audio_end"] = dataset.examples[
        "end_seconds"
    ].to_numpy(dtype=float)

    if len(embeddings) != len(results):
        raise ValueError("Embedding and metadata counts do not match.")

    # if not results["_merge"].eq("both").all():
        # raise ValueError("Some evaluated calls have no matching metadata.")

    # results = results.drop(columns="_merge")

    if np.any(np.linalg.norm(embeddings, axis = 1) ==0):
        raise ValueError("A call produced 0 length embeddings")

    normalized_embeddings = normalize(embeddings, norm = "l2")   

    # These are initial settings, not established optimal values.
    # Importantly, the clustering algorithm never receives individual IDs. 

    clustering_settings = {
        "min_cluster_size": 3,
        "min_samples": 2,
        "metric": "euclidean",
        # "metric": "cosine", 
        "algorithm": "brute",
    }

    clusterer = HDBSCAN(**clustering_settings)
    labels = clusterer.fit_predict(normalized_embeddings)
    # labels = clusterer.fit_predict(embeddings)
    results["cluster"] = labels

    # HDBSCAN assigns -1 to calls it cannot confidently place in a cluster.
    assigned = labels >= 0
    n_clusters = len(set(labels[assigned]))
    noise_fraction = float((~assigned).mean())

    # Score clustering only after it has finished.
    # ARI does not require cluster numbers to match bird label names.
    true_ids = results["individual_id"].to_numpy()
    ari_all = adjusted_rand_score(true_ids, labels)

    # Also report ARI on assigned calls, together with coverage.
    # This score alone can look good if difficult calls were rejected.
    ari_assigned = None
    if (
        assigned.sum() >= 2
        and len(set(true_ids[assigned])) >= 2
        and n_clusters >= 2
    ):
        ari_assigned = float(
            adjusted_rand_score(true_ids[assigned], labels[assigned])
        )

    metrics = {
        "checkpoint": str(args.checkpoint.resolve()),
        "epoch": checkpoint["epoch"],
        "split": args.split,
        "n_calls": len(results),
        "n_individuals": int(results["individual_id"].nunique()),
        "n_clusters": n_clusters,
        "noise_fraction": noise_fraction,
        "ari_all": float(ari_all),
        "ari_assigned": ari_assigned,
        "clustering": clustering_settings,
    }

    # Save a separate evaluation folder beside the checkpoint.
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_dir = args.checkpoint.parent / f"{args.split}_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=False)
    metrics["verification"] = evaluate_verification(
        embeddings,
        results,
        output_dir,
        args.split,
    )
    save_embedding_map(embeddings, results, output_dir, args.split)

    # Embedding row i corresponds to results.csv row i.
    np.save(output_dir / "embeddings.npy", embeddings)
    results.to_csv(output_dir / "results.csv", index=False)

    # Shows which birds contribute calls to each cluster, including noise.
    pd.crosstab(
        results["individual_id"],
        results["cluster"],
    ).to_csv(output_dir / "bird_by_cluster.csv")

    with (output_dir / "metrics.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(metrics, file, indent=2)

    print(f"Checkpoint epoch: {checkpoint['epoch']}")
    print(f"{args.split.capitalize()} calls: {len(results)}")
    print(f"Actual birds: {metrics['n_individuals']}")
    print(f"Clusters found: {n_clusters}")
    print(f"Unassigned calls: {noise_fraction:.1%}")
    print(f"ARI, all calls: {ari_all:.4f}")
    print(f"ARI, assigned calls: {ari_assigned}")
    verification = metrics["verification"]

    print(f"Verification pairs: {verification['n_pairs']}")
    print(f"Verification EER: {verification['eer']:.2%}")
    print(f"Verification ROC-AUC: {verification['roc_auc']:.4f}")

    print(f"Results saved to: {output_dir}")


if __name__ == "__main__":
    main()