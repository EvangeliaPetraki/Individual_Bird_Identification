import argparse
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--evaluation", type=Path, required=True,
        help="Folder containing results.csv and embeddings.npy",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    output = args.output or args.evaluation / "geography_analysis"
    output.mkdir(parents=True, exist_ok=True)

    # These two files must come from the same evaluate.py run.
    calls = pd.read_csv(
        args.evaluation / "results.csv", keep_default_na=False
    )
    vectors = np.load(
        args.evaluation / "embeddings.npy", allow_pickle=False
    )

    required = {"individual_id", "vocalization_type"}
    if not required.issubset(calls.columns):
        raise ValueError(f"results.csv requires columns: {required}")

    if vectors.ndim != 2 or len(vectors) != len(calls):
        raise ValueError("Embedding rows do not match results.csv.")

    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(vectors).all() or (norms == 0).any():
        raise ValueError("Embeddings contain invalid or zero vectors.")

    vectors = vectors.astype(np.float64) / norms
    ids = calls["individual_id"].astype(str).to_numpy()
    types = calls["vocalization_type"].astype(str).to_numpy()
    birds = sorted(set(ids))

    # Keep Call and Song analyses separate.
    prefixes = {bird.rsplit("_", 1)[-1][0] for bird in birds}
    if prefixes == {"C"}:
        vocalization = "Call"
    elif prefixes == {"S"}:
        vocalization = "Song"
    else:
        raise ValueError("Expected only DL_C... or only DL_S... IDs.")

    metadata = pd.read_csv(
        PROJECT_DIR / "Data" / "Metadata.csv",
        sep=";", dtype=str, keep_default_na=False,
    )
    for column in metadata.columns:
        metadata[column] = metadata[column].str.strip()

    if metadata["ID"].duplicated().any():
        raise ValueError("Metadata contains duplicate individual IDs.")

    metadata = metadata.set_index("ID")
    missing = set(birds) - set(metadata.index)
    if missing:
        raise ValueError(f"Missing individual metadata: {sorted(missing)}")

    distances = pd.read_csv(
        PROJECT_DIR / "Data" / f"{vocalization}_distance_matrix.csv"
    )

    # Canonical ordering permits joins regardless of ID1/ID2 order.
    distances[["bird_a", "bird_b"]] = np.sort(
        distances[["ID1", "ID2"]].astype(str).to_numpy(), axis=1
    )
    if distances.duplicated(["bird_a", "bird_b"]).any():
        raise ValueError("Distance table contains duplicate bird pairs.")

    indices = {
        bird: np.flatnonzero(ids == bird)
        for bird in birds
    }

    # Mean of unit-length call embeddings, deliberately NOT renormalized.
    # Its dot product with a query is mean call-to-query cosine similarity.
    means = {
        bird: vectors[indices[bird]].mean(axis=0)
        for bird in birds
    }

    records = []
    for bird_a, bird_b in combinations(birds, 2):
        ia, ib = indices[bird_a], indices[bird_b]
        similarities = vectors[ia] @ vectors[ib].T

        shared_types = sorted(set(types[ia]) & set(types[ib]))
        matched_type_means = []
        for call_type in shared_types:
            block = similarities[
                np.ix_(types[ia] == call_type, types[ib] == call_type)
            ]
            matched_type_means.append(float(block.mean()))

        ma, mb = metadata.loc[bird_a], metadata.loc[bird_b]
        records.append({
            "bird_a": bird_a,
            "bird_b": bird_b,
            "population_a": ma["Population"],
            "population_b": mb["Population"],
            "same_population": ma["Population"] == mb["Population"],
            "same_recorder": ma["Recorder"] == mb["Recorder"],
            "same_date": ma["Date"] == mb["Date"],
            "n_calls_a": len(ia),
            "n_calls_b": len(ib),
            "mean_cosine": float(similarities.mean()),
            # Equal weight per shared type, rather than per call pair.
            "same_type_cosine": (
                float(np.mean(matched_type_means))
                if matched_type_means else np.nan
            ),
            "n_shared_types": len(shared_types),
        })

    if not records:
        raise ValueError("At least two evaluated birds are required.")

    pairs = pd.DataFrame(records).merge(
        distances[["bird_a", "bird_b", "Distance", "Jaccard"]],
        on=["bird_a", "bird_b"],
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    if not pairs["_merge"].eq("both").all():
        raise ValueError("Some evaluated bird pairs lack distance data.")

    pairs = pairs.drop(columns="_merge")
    pairs[["Distance", "Jaccard"]] = pairs[
        ["Distance", "Jaccard"]
    ].apply(pd.to_numeric, errors="raise")

    if (
        not np.isfinite(pairs[["Distance", "Jaccard"]].to_numpy()).all()
        or pairs["Distance"].lt(0).any()
        or not pairs["Jaccard"].between(0, 1).all()
    ):
        raise ValueError("Invalid distance or Jaccard values.")

    pairs.to_csv(output / "bird_pairs.csv", index=False)

    # Each plotted point represents one unordered pair of different birds.
    fig, axes = plt.subplots(
        2, 2, figsize=(12, 9), constrained_layout=True
    )
    for row, within_only in enumerate([False, True]):
        subset = (
            pairs.loc[pairs["same_population"]]
            if within_only else pairs
        )
        label = "Within populations" if within_only else "All populations"

        for column, x_column in enumerate(["Distance", "Jaccard"]):
            ax = axes[row, column]
            ax.scatter(
                subset[x_column], subset["mean_cosine"],
                s=18, alpha=0.45, label="All call types",
            )
            matched = subset.dropna(subset=["same_type_cosine"])
            ax.scatter(
                matched[x_column], matched["same_type_cosine"],
                s=20, alpha=0.55, marker="x",
                label="Matching call types",
            )

            if x_column == "Distance":
                # Allows zero distances without dropping those pairs.
                ax.set_xscale("symlog", linthresh=500)
                ax.set_xlabel("Supplied geographic distance (m)")
            else:
                ax.set_xlabel("Repertoire Jaccard similarity")

            ax.set_ylabel("Mean cosine similarity")
            ax.set_title(f"{label}: {len(subset)} bird pairs")
            ax.legend(fontsize=8)

    fig.savefig(output / "similarity_geography.png", dpi=180)
    plt.close(fig)

    distance_lookup = {
        (r.bird_a, r.bird_b): r.Distance
        for r in pairs.itertuples(index=False)
    }

    # For each query call, select the most similar DIFFERENT bird
    # within its population. This characterizes wrong alternatives;
    # it is not an identification accuracy estimate.
    retrieval = []
    for query_bird in birds:
        population = metadata.loc[query_bird, "Population"]
        candidates = [
            bird for bird in birds
            if bird != query_bird
            and metadata.loc[bird, "Population"] == population
        ]

        # One alternative gives no meaningful geographic preference test.
        if len(candidates) < 2:
            continue

        candidate_means = np.stack([means[b] for b in candidates])
        query_indices = indices[query_bird]
        scores = vectors[query_indices] @ candidate_means.T

        candidate_distances = np.array([
            distance_lookup[tuple(sorted((query_bird, bird)))]
            for bird in candidates
        ])
        for local_index, query_index in enumerate(query_indices):
            # Average over exact score ties rather than using ID order.
            winners = np.flatnonzero(
                scores[local_index] == scores[local_index].max()
            )
            retrieval.append({
                "query_row": int(query_index),
                "query_bird": query_bird,
                "population": population,
                "n_candidate_birds": len(candidates),
                "n_tied_winners": len(winners),
                "selected_distance_m": float(
                    candidate_distances[winners].mean()
                ),
                # Expected distance if choosing a candidate bird uniformly.
                "uniform_expected_distance_m": float(
                    candidate_distances.mean()
                ),
            })

    retrieval = pd.DataFrame(retrieval)
    if not retrieval.empty:
        retrieval.to_csv(
            output / "wrong_matches_by_call.csv", index=False
        )
        by_bird = retrieval.groupby(
            ["query_bird", "population"], as_index=False
        ).agg(
            n_queries=("query_row", "size"),
            selected_distance_m=("selected_distance_m", "mean"),
            uniform_expected_distance_m=(
                "uniform_expected_distance_m", "mean"
            ),
        )
        by_bird["distance_difference_m"] = (
            by_bird["selected_distance_m"]
            - by_bird["uniform_expected_distance_m"]
        )
        by_bird.to_csv(
            output / "wrong_matches_by_bird.csv", index=False
        )

        print(f"Eligible query birds: {len(by_bird)}")
        print(
            "Bird-balanced mean selected-minus-uniform distance: "
            f"{by_bird['distance_difference_m'].mean():.1f} m"
        )
        print("Negative values indicate closer-than-uniform wrong matches.")
    else:
        print("Too few within-population alternatives for wrong-match analysis.")

    print(f"Bird pairs: {len(pairs)}")
    print(f"Within-population pairs: {pairs['same_population'].sum()}")
    print(f"Output: {output.resolve()}")


if __name__ == "__main__":
    main()