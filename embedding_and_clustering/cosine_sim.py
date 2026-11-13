from pathlib import Path
import numpy as np
import pandas as pd

from pipeline_config import EMBEDDINGS_DIR, ANALYSIS_DIR

TABLE_PATH = ANALYSIS_DIR / "analysis_table.csv"
OUTPUT_DIR = ANALYSIS_DIR / "Cosine_Similarity"


def load_embedding(filename, EMBEDDINGS_DIR):

    # Load the embedding for the given filename 
    path = EMBEDDINGS_DIR / filename
    
    # Read the numeric .npy array without allowing serialized Python objects.
    vector = np.load(path, allow_pickle=False)

    # Require a feature vector for each call rather than a matrix of window embeddings.
    if vector.ndim !=1:
        raise ValueError(f"Expected a 1D embedding: {path}")

    # Reject NaN and infinite values before they reach normalization, PCA, or clustering.
    if not np.isfinite(vector).all():
        raise ValueError(f"Nonfinite embedding valyes: {path}")

    # Use double precision for normalization and dot products to limit rounding error.
    vector = vector.astype(np.float64)
    # Compute Euclidean length: the square root of the sum of squared embedding features.
    length = np.linalg.norm(vector)

    # Reject all-zero vectors because they have no direction and cannot be normalized to unit length.
    if length == 0: 
        raise ValueError(f"Cannot normalize a zero vector: {path}")

    # Unit-length vectors allow cosine similarity to be computed directly using their dot product.
    return vector / length

def compare_vocalizations_within_individuals(TABLE_PATH, OUTPUT_DIR, EMBEDDINGS_DIR):
    table = pd.read_csv(
            TABLE_PATH,
            # Read identifiers and population labels as text, preserving their categorical meaning.
            dtype = str,
            # Keep blank CSV cells as empty strings so the checks below detect them explicitly.
            keep_default_na = False,
        )

    required = {
            "embedding_file",
            "individual_id",
            "population",
            "vocalization_type",
        }
    
    # Find required column names that are absent from the input table.
    missing = required - set(table.columns)

    if missing:
        raise ValueError(f"Missing table columns: {missing}")

    # Stop before loading or clustering if there are no observations.
    if table.empty:
        raise ValueError("The analysis table is empty.")

    for column in required: 
        # Remove surrounding whitespace so labels and filenames match consistently.
        table[column] = table[column].str.strip()
        # Reject any row missing a required filename or biological label.
        if table[column].eq("").any():
            raise ValueError(f"Empty values in column: {column}")

    # Prevent the same embedding from being counted more than once in the analysis.
    if table["embedding_file"].duplicated().any():
        raise ValueError("Duplicate embedding filenames in analysis table.")

    pair_rows = []
    summary_rows = []

    # Process each bird separately; no comparisons between different birds are calculated here.
    for individual_id, group in table.groupby(
        "individual_id", sort = False
    ):
        # Give each bird consecutive row indices matching the embedding matrix positions.
        group = group.reset_index(drop = True)

        # Find distinct population labels for this bird to check that its metadata is consistent.
        populations = group["population"].unique()

        if len(populations) != 1: 
            raise ValueError(
                f"{individual_id} has multiple populations."
            )

        population = populations[0]
        n_vocalizations = len(group)

        # Start with undefined similarities (NaN); zero pairs does not mean zero similarity.
        summary = {
            "individual_id": individual_id,
            "population": population,
            "n_vocalizations": n_vocalizations,
            "n_vocalization_types": group["vocalization_type"].nunique(),
            "n_pairs": 0,
            "mean_similarity": np.nan,
            "median_similarity": np.nan,
            "min_similarity": np.nan,
            "max_similarity": np.nan,
            "n_same_type_pairs": 0,
            "mean_same_type_similarity": np.nan,
            "n_different_type_pairs": 0,
            "mean_different_type_similarity": np.nan,
        }

        # A bird with one call has no within-individual pairs.
        if n_vocalizations <2: 
            summary_rows.append(summary)
            # Keep the one-call bird in the summary, but skip calculations that require a pair.
            continue

        # Each row contains one normalized call embedding.
        # Stack vectors in metadata order into an n_vocalizations by n_features matrix; unequal vector sizes raise an error.
        embeddings = np.stack([
            load_embedding(filename, EMBEDDINGS_DIR)
            for filename in group["embedding_file"]
        ])

        # Entry [i, j] is the cosine similarity of vocalizations i and j.
        # Matrix multiplication calculates every pairwise dot product; normalization makes each one a cosine similarity. ??? I dont understand what is happening. Also what is this @ symbol doing
        similarities = embeddings @ embeddings.T
        # embeddings is a matrix with one call per row and one embedding feature per column. 
        # .T transposes that matrix: rows become columns. 
        # The @ symbol performs matrix multiplication. Here, it calculates the dot product of every call vector with every other call vector.
        # A dot product multiplies corresponding features and adds the results

        # Clamp tiny floating-point excursions beyond the mathematical cosine range, without otherwise rescaling scores. Cosine similarity must lie between −1 and 1. However, computers store decimal numbers with limited precision. np.clip() restricts values to the specified range
        similarities = np.clip(similarities, -1.0, 1.0)

        # Keep only the upper triangle, excluding the diagonal.
        # This removes self-comparisons and duplicate reversed pairs. 
        #Imagine a matrix with comparisons
        #        A       B       C
        # A     A-A    A-B     A-C
        # B     B-A    B-B     B-C
        # C     C-A    C-B     C-C

        # A-A, B-B, C-C comparisons are 1
        # A-B = B-A etc
        # So we only want the upper triangle of comparisons
        first, second = np.triu_indices(n_vocalizations, k=1)

        # Paired indexing extracts one score for each selected pair, excluding diagonal self-similarities near 1. ??? how do the first and second work
        # np.triu_indices() returns:
            # first  = [0, 0, 1]
            # second = [1, 2, 2]
        # The command below extracts the difference between each pair
        
        
        scores = similarities[first, second]

        # Keep labels aligned with embedding rows so pair indices also select the correct call types.
        vocalization_types = group["vocalization_type"].to_numpy()
        filenames = group["embedding_file"].to_numpy()

        # Create one Boolean per pair: True for matching call types, False for different types. ??? how does this function work
        same_type = vocalization_types[first] == vocalization_types[second] 

        # Iterate through aligned pair indices, scores, and type matches to retain traceable call-level comparisons.
        for i,j, score, same in zip(
            first, second, scores, same_type
        ):
            pair_rows.append({
                "individual_id": individual_id,
                "population": population,
                "embedding_1": filenames[i],
                "embedding_2": filenames[j],
                "vocalization_type_1": vocalization_types[i],
                "vocalization_type_2": vocalization_types[j],
                "same_vocalization_type": bool(same),
                "cosine_similarity": float(score),
            })

        # Summarize this bird's unique pairs; pairs share vocalizations, so they are not independent observations.
        summary.update({
            "n_pairs": len(scores),
            # Average all pairs for this bird, including both matching and different call types.
            "mean_similarity": float(scores.mean()),
            # Report the middle pairwise similarity, which is less sensitive to extreme scores than the mean.
            "median_similarity": float(np.median(scores)),
            "min_similarity": float(scores.min()),
            "max_similarity": float(scores.max()),
            # Adding Boolean values counts True entries, giving the number of matching-type pairs.
            "n_same_type_pairs": int(same_type.sum()),
            "mean_same_type_similarity": (
                # Average only pairs with matching call types to reduce mixing of type and individual effects.
                float(scores[same_type].mean())
                # Compute this mean only when a matching-type pair exists; otherwise retain an undefined value.
                if same_type.any()
                else np.nan
            ),
            # Invert the Boolean mask to count pairs whose annotated call types differ.
            "n_different_type_pairs": int((~same_type).sum()),
            "mean_different_type_similarity": (
                # Average similarities across different call types produced by this same bird.
                float(scores[~same_type].mean())
                # Avoid taking the mean of an empty selection when all pairs have matching call types.
                if (~same_type).any()
                else np.nan
            ),
        })

        summary_rows.append(summary)

    # Create missing output directories and allow reuse of an existing directory.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    pair_columns = [
        "individual_id",
        "population",
        "embedding_1",
        "embedding_2",
        "vocalization_type_1",
        "vocalization_type_2",
        "same_vocalization_type",
        "cosine_similarity",
    ]

    # Save one row per unique within-bird pair; explicit columns also preserve headers if there are no pairs.
    pd.DataFrame(pair_rows, columns=pair_columns).to_csv(
        OUTPUT_DIR / "within_individual_pairs.csv",
        # Exclude the pandas row index from the exported CSV.
        index=False,
        # Include a UTF-8 byte-order mark to help spreadsheet software recognize the file encoding.
        encoding="utf-8-sig",
    )

    summary_table = pd.DataFrame(summary_rows)

    # Save one row per bird; undefined similarities appear as blank cells, not numerical zeros.
    summary_table.to_csv(
        OUTPUT_DIR / "within_individual_summary.csv",
        # Exclude the pandas row index from the exported CSV.
        index=False,
        # Include a UTF-8 byte-order mark to help spreadsheet software recognize the file encoding.
        encoding="utf-8-sig",
    )

    print(f"Individuals: {len(summary_table)}")
    print(f"Unique within-individual pairs: {len(pair_rows)}")
    print(f"Results saved in: {OUTPUT_DIR}")

    return summary_table

def compare_vocalizations_within_populations(TABLE_PATH, OUTPUT_DIR, EMBEDDINGS_DIR):
    table = pd.read_csv(
        TABLE_PATH,
        # Read identifiers and population labels as text, preserving their categorical meaning.
        dtype = str,
        # Keep blank CSV cells as empty strings so the checks below detect them explicitly.
        keep_default_na=False
    )

    data = table.copy()

    required = [
        "embedding_file",
        "individual_id",
        "population",
        "vocalization_type",
    ]

    for column in required:
        data[column] = data[column].astype(str).str.strip()

        if data[column].eq("").any():
            raise ValueError(f"Missing values in: {column}")

    if data["embedding_file"].duplicated().any():
        raise ValueError("Duplicate embedding filenames.")

    # Each individual must belong to one population.
    population_counts = data.groupby(
        "individual_id"
    )["population"].nunique()

    if population_counts.gt(1).any():
        raise ValueError("Some individuals have multiple populations.")

    pair_rows = []

    # Never compare vocalizations belonging to different populations.
    for population, group in data.groupby(
        "population", sort=False
    ):

    # Keep bird-pair ordering consistent in subsequent summaries.
        group = group.sort_values(
            ["individual_id", "embedding_file"]
        ).reset_index(drop=True)

        if len(group) < 2:
            continue

        embeddings = np.stack([
            load_embedding(filename, EMBEDDINGS_DIR)
            for filename in group["embedding_file"]
        ])

        similarities = np.clip(
            embeddings @ embeddings.T,
            -1.0,
            1.0,
        )

        # Select each unordered pair once and omit self-comparisons.
        first, second = np.triu_indices(len(group), k=1)

        bird_ids = group["individual_id"].to_numpy()
        vocalization_types = group["vocalization_type"].to_numpy()
        filenames = group["embedding_file"].to_numpy()

        for i, j in zip(first, second):
            same_bird = bird_ids[i] == bird_ids[j]
            same_type = vocalization_types[i] == vocalization_types[j]

            pair_rows.append({
                "population": population,
                "individual_1": bird_ids[i],
                "individual_2": bird_ids[j],
                "embedding_1": filenames[i],
                "embedding_2": filenames[j],
                "vocalization_type_1": vocalization_types[i],
                "vocalization_type_2": vocalization_types[j],
                "bird_relation": (
                    "same_bird" if same_bird else "different_birds"
                ),
                "type_relation": (
                    "same_type" if same_type else "different_types"
                ),
                "cosine_similarity": float(similarities[i, j]),
            })

    if not pair_rows:
        raise ValueError("No within-population pairs available.")

    pairs = pd.DataFrame(pair_rows)

    # Summarize each bird separately for within-bird comparisons,
    # and each distinct bird pair for between-bird comparisons.
    # This reduces domination by birds contributing many call pairs.
    bird_pair_summary = (
        pairs.groupby(
            [
                "population",
                "bird_relation",
                "type_relation",
                "individual_1",
                "individual_2",
            ],
            sort=False,
        )
        .agg(
            n_call_pairs=("cosine_similarity", "size"),
            mean_similarity=("cosine_similarity", "mean"),
            median_similarity=("cosine_similarity", "median"),
        )
        .reset_index()
    )

    # These statistics pool call pairs, giving more weight to birds
    # with more recorded vocalizations.
    comparison_columns = [
        "population",
        "bird_relation",
        "type_relation",
    ]

    pooled_summary = (
        pairs.groupby(comparison_columns, sort=False)
        .agg(
            n_call_pairs=("cosine_similarity", "size"),
            pooled_mean_similarity=("cosine_similarity", "mean"),
        )
        .reset_index()
    )

    # Average bird or bird-pair means with equal weight per unit.
    unit_summary = (
        bird_pair_summary.groupby(comparison_columns, sort=False)
        .agg(
            n_birds_or_bird_pairs=("mean_similarity", "size"),
            mean_unit_similarity=("mean_similarity", "mean"),
            median_unit_similarity=("mean_similarity", "median"),
        )
        .reset_index()
    )

    comparison_summary = pooled_summary.merge(
        unit_summary,
        on=comparison_columns,
        validate="one_to_one",
    )

    # Preserve a breakdown by exact call type for matching-type pairs.
    # Otherwise, mixing several types could hide different patterns.
    same_type_details = (
        pairs.loc[pairs["type_relation"].eq("same_type")]
        .groupby(
            [
                "population",
                "vocalization_type_1",
                "bird_relation",
                "individual_1",
                "individual_2",
            ],
            sort=False,
        )
        .agg(
            n_call_pairs=("cosine_similarity", "size"),
            mean_similarity=("cosine_similarity", "mean"),
        )
        .reset_index()
        .rename(columns={"vocalization_type_1": "vocalization_type"})
    )

    output_dir = Path(OUTPUT_DIR) / "Within_Population"
    output_dir.mkdir(parents=True, exist_ok=True)

    outputs = {
        "call_pairs.csv": pairs,
        "bird_pair_summary.csv": bird_pair_summary,
        "population_comparison_summary.csv": comparison_summary,
        "same_type_details.csv": same_type_details,
    }

    for filename, results in outputs.items():
        results.to_csv(
            output_dir / filename,
            index=False,
            encoding="utf-8-sig",
        )

    print(f"Within-population results saved in: {output_dir}")

def plot_population_comparisons(output_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    folder = Path(output_dir) / "Within_Population"
    summary_path = folder / "bird_pair_summary.csv"

    data = pd.read_csv(
        summary_path,
        dtype={"population": str},
    )

    if data.empty:
        raise ValueError("No within-population results to plot.")

    def population_sort_key(value):
        value = str(value)
        return (0, int(value)) if value.isdigit() else (1, value)

    populations = sorted(
        data["population"].unique(),
        key=population_sort_key,
    )

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(max(14, len(populations) * 0.8), 10),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )

    comparisons = [
        ("same_type", "Same call type"),
        ("different_types", "Different call types"),
    ]

    relations = [
        ("same_bird", "Within bird", "tab:blue", -0.17),
        ("different_birds", "Between birds", "tab:orange", 0.17),
    ]

    # Reproducible horizontal jitter separates overlapping points.
    # It changes display positions only, not similarity values.
    rng = np.random.default_rng(42)

    for ax, (type_relation, title) in zip(axes, comparisons):
        for position, population in enumerate(populations):
            if position % 2 == 0:
                ax.axvspan(
                    position - 0.5,
                    position + 0.5,
                    color="gray",
                    alpha=0.08,
                    zorder=0,
                )

            for relation, label, color, offset in relations:
                mask = (
                    data["population"].eq(population)
                    & data["type_relation"].eq(type_relation)
                    & data["bird_relation"].eq(relation)
                )

                values = data.loc[
                    mask, "mean_similarity"
                ].to_numpy(dtype=float)

                values = values[np.isfinite(values)]

                # An absent group is not a similarity of zero.
                if len(values) == 0:
                    continue

                center = position + offset

                # Show spread when more than one unit is available.
                if len(values) >= 2:
                    box = ax.boxplot(
                        [values],
                        positions=[center],
                        widths=0.25,
                        patch_artist=True,
                        showfliers=False,
                        manage_ticks=False,
                        zorder=1,
                    )

                    box["boxes"][0].set_facecolor(color)
                    box["boxes"][0].set_alpha(0.18)
                    box["medians"][0].set_color(color)

                    for element in ["whiskers", "caps"]:
                        for line in box[element]:
                            line.set_color(color)
                            line.set_alpha(0.6)

                jitter = rng.uniform(
                    -0.07, 0.07, size=len(values)
                )

                ax.scatter(
                    center + jitter,
                    values,
                    color=color,
                    s=23,
                    alpha=0.65,
                    edgecolors="none",
                    zorder=3,
                )

                # Every bird or bird-pair mean receives equal weight.
                ax.scatter(
                    center,
                    values.mean(),
                    color="black",
                    marker="D",
                    s=35,
                    zorder=4,
                )

                # Counts refer to birds or bird pairs, not call pairs.
                ax.text(
                    center,
                    0.02,
                    f"n={len(values)}",
                    transform=ax.get_xaxis_transform(),
                    ha="center",
                    va="bottom",
                    rotation=90,
                    fontsize=7,
                    color=color,
                )

        ax.set_title(title)
        ax.set_ylabel("Mean cosine similarity")
        ax.set_ylim(-1.05, 1.05)
        ax.set_xlim(-0.5, len(populations) - 0.5)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)

    axes[-1].set_xticks(np.arange(len(populations)))
    axes[-1].set_xticklabels(populations)
    axes[-1].set_xlabel("Population")

    legend_handles = [
        Line2D(
            [], [],
            marker="o",
            color="tab:blue",
            linestyle="none",
            label="Within bird: one dot per bird",
        ),
        Line2D(
            [], [],
            marker="o",
            color="tab:orange",
            linestyle="none",
            label="Between birds: one dot per bird pair",
        ),
        Line2D(
            [], [],
            marker="D",
            color="black",
            linestyle="none",
            label="Mean of unit means",
        ),
    ]

    axes[0].legend(
        handles=legend_handles,
        loc="lower left",
        fontsize=8,
    )

    fig.suptitle(
        "Cosine similarity within populations\n"
        "Boxes show quartiles and median; dots show bird or bird-pair means",
        fontsize=14,
    )

    for extension in ["png", "pdf"]:
        fig.savefig(
            folder / f"population_comparisons.{extension}",
            dpi=200,
        )

    plt.close(fig)

    print(f"Population comparison plots saved in: {folder}")

def plot_within_bird_similarity(summary_table, output_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    data = summary_table.copy()

    def population_sort_key(value):
        value = str(value)
        return (0, int(value)) if value.isdigit() else (1, value)

    populations = sorted(
        data["population"].unique(),
        key=population_sort_key,
    )

    if not populations:
        raise ValueError("No individuals available to plot.")

    # A wide figure keeps individual labels readable when exported.
    fig, ax = plt.subplots(
        figsize=(max(16, len(data) * 0.27), 7),
        constrained_layout=True,
    )

    same_color = "tab:blue"
    different_color = "tab:orange"

    tick_positions = []
    tick_labels = []
    next_position = 0

    for group_index, population in enumerate(populations):
        birds = data.loc[
            data["population"] == population
        ].copy()

        # Sort bird IDs numerically within each population.
        bird_numbers = birds["individual_id"].str.extract(
            r"(\d+)$", expand=False
        )
        birds["_bird_number"] = pd.to_numeric(
            bird_numbers, errors="coerce"
        )
        birds = birds.sort_values(
            ["_bird_number", "individual_id"]
        )

        x = np.arange(len(birds)) + next_position

        same = birds[
            "mean_same_type_similarity"
        ].to_numpy(dtype=float)

        different = birds[
            "mean_different_type_similarity"
        ].to_numpy(dtype=float)

        has_same = np.isfinite(same)
        has_different = np.isfinite(different)
        has_both = has_same & has_different

        # Alternate backgrounds to distinguish population groups.
        ax.axvspan(
            x[0] - 0.5,
            x[-1] + 0.5,
            color="gray",
            alpha=0.10 if group_index % 2 == 0 else 0.03,
            zorder=0,
        )

        # Place population labels above their groups.
        ax.text(
            (x[0] + x[-1]) / 2,
            1.02,
            f"Pop. {population}",
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=9,
        )

        for position in np.flatnonzero(has_both):
            ax.plot(
                [x[position], x[position]],
                [same[position], different[position]],
                color="gray",
                linewidth=1,
                alpha=0.7,
                zorder=2,
            )

        ax.scatter(
            x[has_same],
            same[has_same],
            color=same_color,
            marker="o",
            s=35,
            zorder=3,
        )

        ax.scatter(
            x[has_different],
            different[has_different],
            color=different_color,
            marker="x",
            s=35,
            zorder=4,
        )

        # Retain birds with no eligible pairs on the horizontal axis.
        for position in np.flatnonzero(
            ~(has_same | has_different)
        ):
            ax.text(
                x[position],
                0.03,
                "No pairs",
                transform=ax.get_xaxis_transform(),
                rotation=90,
                ha="center",
                va="bottom",
                fontsize=7,
                color="gray",
            )

        tick_positions.extend(x.tolist())
        tick_labels.extend(birds["individual_id"].tolist())

        # Leave an extra position between populations.
        next_position = x[-1] + 2

    ax.set_xticks(tick_positions)
    ax.set_xticklabels(
        tick_labels,
        rotation=90,
        fontsize=8,
    )

    ax.set_xlabel("Individual, grouped by population")
    ax.set_ylabel("Mean cosine similarity")
    ax.set_ylim(-1.05, 1.05)
    ax.set_xlim(tick_positions[0] - 1, tick_positions[-1] + 1)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)

    legend_handles = [
        Line2D(
            [], [],
            color=same_color,
            marker="o",
            linestyle="none",
            label="Same call type",
        ),
        Line2D(
            [], [],
            color=different_color,
            marker="x",
            linestyle="none",
            label="Different call types",
        ),
    ]

    ax.legend(
        handles=legend_handles,
        loc="lower right",
    )

    fig.suptitle(
        "Within-bird cosine similarity\n"
        "Each marker is a mean across unique call pairs",
        fontsize=15,
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # PNG for quick viewing; PDF for zooming without losing clarity.
    for extension in ["png", "pdf"]:
        output_path = (
            output_dir / f"within_bird_dot_plot.{extension}"
        )
        fig.savefig(output_path, dpi=200)

    plt.close(fig)

    print(f"Dot plots saved in: {output_dir}")

def main():

    individual_summary = compare_vocalizations_within_individuals(TABLE_PATH, OUTPUT_DIR, EMBEDDINGS_DIR)
    plot_within_bird_similarity(individual_summary, OUTPUT_DIR)

    compare_vocalizations_within_populations(TABLE_PATH, OUTPUT_DIR, EMBEDDINGS_DIR)
    plot_population_comparisons(OUTPUT_DIR)


# Execute the analysis when launched directly, but not when this file is imported.
if __name__ == "__main__":
    main()
