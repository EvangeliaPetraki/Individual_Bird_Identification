import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.cluster import HDBSCAN
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import normalize
from torch.utils.data import DataLoader

from model import Resnet18_Classifier
from prepare_dataset import BirdDataset
from preprocessor import PasserinePreprocessor
from pipeline_config import PROJECT_DIR, VOCALIZATION

def keep_samples(samples):
    return samples

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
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

    model = Resnet18_Classifier(
        num_classes=settings["num_classes"]
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)

    # Evaluation mode prevents BatchNorm statistics from changing.
    model.eval()

     # Use the same preprocessing settings used during training.
    preprocessor = PasserinePreprocessor()

    dataset = BirdDataset(
        PROJECT_DIR / "Data" / "Splits" / VOCALIZATION / "validation.csv",
        preprocessor= preprocessor,
    )

    dataset.bypass_augmentations = True

    # Ensure validation identities were not training identities.
    training_ids = set(settings["class_mapping"])
    validation_ids = set(dataset.examples["individual_id"])

    if training_ids & validation_ids:
        raise ValueError("Training and validation individuals overlap.")

    # Preserve manifest order so saved embeddings match their metadata rows.
    loader = DataLoader(
        dataset,
        batch_size=8,
        shuffle=False,
        num_workers=0,
        collate_fn=keep_samples,
    )

    embedding_batches = []
    records = []

    # No gradients are needed: we are measuring, not updating the model.
    with torch.no_grad(): 
        for batch_samples in loader: 
            inputs = torch.stack(
                [sample.data for sample in batch_samples]
            ).to(device)

            embeddings, _ = model(inputs)

            if not torch.isfinite(embeddings).all().item():
                raise ValueError("Non-finite embeddigns detected.")

            embedding_batches.append(embeddings.cpu().numpy())

            for sample in batch_samples:
                records.append({
                    "example_id": sample.clip_id,
                    "individual_id": sample.individual_id,
                })

    # Each row represents one call, with 512 features.
    embeddings = np.concatenate(embedding_batches, axis=0)
    results = pd.DataFrame(records)

    # Attach metadata without changing the embedding/result row order.
    metadata = dataset.examples[
        ["example_id", "population", "vocalization_type"]
    ].copy()

    results = results.merge(
        metadata,
        on="example_id",
        how="left",
        sort=False,
        validate="one_to_one",
        indicator=True,
    )

    if not results["_merge"].eq("both").all():
        raise ValueError("Some evaluated calls have no matching metadata.")

    results = results.drop(columns="_merge")

    if np.any(np.linalg.norm(embeddings, axis = 1) ==0):
        raise ValueError("A call produced 0 length embeddings")

    normalized_embeddings = normalize(embeddings, norm = "l2")   

    # These are initial settings, not established optimal values.
    # Importantly, the clustering algorithm never receives individual IDs. 

    clustering_settings = {
        "min_cluster_size": 3,
        "min_samples": 2,
        "metric": "euclidean",
    }

    clusterer = HDBSCAN(**clustering_settings)
    labels = clusterer.fit_predict(normalized_embeddings)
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
        "split": "validation",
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
    output_dir = args.checkpoint.parent / f"validation_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=False)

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
    print(f"Validation calls: {len(results)}")
    print(f"Actual birds: {metrics['n_individuals']}")
    print(f"Clusters found: {n_clusters}")
    print(f"Unassigned calls: {noise_fraction:.1%}")
    print(f"ARI, all calls: {ari_all:.4f}")
    print(f"ARI, assigned calls: {ari_assigned}")
    print(f"Results saved to: {output_dir}")


if __name__ == "__main__":
    main()