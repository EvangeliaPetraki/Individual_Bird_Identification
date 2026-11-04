from pathlib import Path
import matplotlib
# Use a noninteractive plotting backend so figures can be saved without opening windows.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.cluster import HDBSCAN
from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize

from pipeline_config import EMBEDDINGS_DIR, ANALYSIS_DIR

TABLE_PATH = ANALYSIS_DIR / "analysis_table.csv"
OUTPUT_DIR = ANALYSIS_DIR / "HDBSCAN"

# # Resolve paths relative to this script, regardless of the terminal working directory.
# PROJECT_DIR = Path(__file__).resolve().parent
# TABLE_PATH = PROJECT_DIR / "Analysis" / "analysis_table.csv"
# EMBEDDINGS_DIR = PROJECT_DIR / "Call_Embeddings"
# OUTPUT_DIR = PROJECT_DIR / "Analysis"/ "HDBSCAN"

# Smallest permitted cluster: groups containing fewer than five calls are not retained.
MIN_CLUSTER_SIZE = 5
# Density is estimated using three neighbors including the call itself; larger values are more conservative.
MIN_SAMPLES = 3
# Keep enough principal components to explain at least 95% of the normalized embedding variance.
PCA_VARIANCE = 0.95

# Load one embedding per table row, preserving the row order so labels remain aligned.
def load_embeddings(table): 
    vectors = []

    # Load the embeddings for each call in the table
    for filename in table["embedding_file"]:
        path = EMBEDDINGS_DIR / filename
        # Read the numeric .npy array without allowing serialized Python objects.
        vector = np.load(path, allow_pickle=False)

        # Require a feature vector for each call rather than a matrix of window embeddings.
        if vector.ndim !=1:
            raise ValueError(f"Expected a 1D embedding: {path}")

        # Reject NaN and infinite values before they reach normalization, PCA, or clustering.
        if not np.isfinite(vector).all():
            raise ValueError(f"Nonfinite embedding valyes: {path}")

        # Reject all-zero vectors because they have no direction and cannot be normalized to unit length.
        if np.linalg.norm(vector) == 0: 
            raise ValueError(f"Zero-length embedding vector: {path}")

        vectors.append(vector)

    # Check that all vectors have the same dimension
    # Stack calls into rows and features into columns; convert to double precision for numerical processing.
    return np.stack(vectors).astype(np.float64)

# Recolor the same two-dimensional call coordinates using a selected label column.
def plot_categories(ax, coordinates, categories, title): 

    # Use strings consistently for category comparisons, sorting, and legend labels.
    categories = np.array(categories).astype(str)

    # Sort integer labels numerically before text labels, avoiding an order such as 1, 10, 2.
    def sort_key(value): 
        try: 
            return (0, int(value))

        # Labels such as C60 or DL_C62 are not integers, so sort them as text instead.
        except ValueError: 
            return (1, value)

    # Remove duplicate labels and establish a consistent plotting order within this panel.
    values = sorted(set(categories), key = sort_key) 
    # Allocate colors per panel; the same color in another panel need not mean the same category.
    colors = plt.get_cmap("turbo", max(len(values), 2))

    for index, value in enumerate(values): 
        # Select only the calls belonging to the current category.
        mask = categories == value
        # Treat -1 as unassigned only in the cluster panel, rather than as a biological category.
        is_noise = title == "HDBSCAN cluster" and value == "-1"

        # Draw the selected calls; positions are shared across panels while colors reflect this category.
        ax.scatter(
            # Use the first display principal component for horizontal positions.
            coordinates[mask, 0],
            # Use the second display principal component for vertical positions.
            coordinates[mask, 1],
            # Set marker area in squared points.
            s = 22, 
            # Make points partly transparent so overlapping calls are easier to see.
            alpha = 0.7,
            # Show unassigned calls in gray and assigned categories in their allocated colors.
            color = "lightgray" if is_noise else colors(index), 
            label = "Noise (-1)"if is_noise else value,
            # Omit marker outlines to reduce clutter.
            edgecolors = "none",
        )
    
    ax.set_title(title)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")

    #Large category sets are easier to inspect in the saved CSVs.
    if len(values) <=25:
        ax.legend(
            fontsize = 7,
            ncol = 2,
            # Let Matplotlib choose a legend position that minimizes overlap with plotted content.
            loc="best",
            title = "Category",
        )
    else: 
        # For large category sets, show a category count instead of an oversized legend.
        ax.text(
            0.02, 
            0.98,
            f"{len(values)} categories; legend omitted", 
            # Interpret text positions relative to the panel: (0, 0) is bottom left and (1, 1) is top right.
            transform = ax.transAxes,
            va = "top",
            fontsize = 8,
        )

# Cluster the supplied features, then save assignments, biological compositions, and display plots.
def run_experiment(table, features, coordinates, name, representation, retained_variance):
    folder = OUTPUT_DIR / name
    # Create the experiment directory and any missing parents; allow an existing output directory.
    folder.mkdir(parents=True, exist_ok=True)

    # Configure clustering using acoustic features only; ground-truth labels do not guide fitting.
    model = HDBSCAN(min_cluster_size = MIN_CLUSTER_SIZE, 
                    min_samples = MIN_SAMPLES,
                    # Measure straight-line distances in the supplied feature space.
                    metric = "euclidean",
                    # Select clusters using excess of mass, which balances cluster size and persistence across density levels.
                    cluster_selection_method = "eom",
                    # Do not select the hierarchy root as one overall cluster; this does not guarantee multiple clusters.
                    allow_single_cluster = False,
                    )

    # Fit the density hierarchy and assign a cluster ID to each call; -1 denotes an unassigned call.
    labels = model.fit_predict(features)

    # Keep the input metadata intact while adding experiment-specific results.
    results = table.copy()
    results["cluster"] = labels
    # Store within-cluster membership strength, not confidence in a biological label; noise receives zero.
    results["membership_strength"] = model.probabilities_
    results["plot_pc1"] = coordinates[:,0]
    results["plot_pc2"] = coordinates[:,1]

    # Save call-level metadata, cluster assignments, membership strengths, and display coordinates.
    results.to_csv(
        folder / "cluster_assignmends.csv",
        # Exclude the pandas row index from the exported CSV.
        index = False,
        # Write UTF-8 with a byte-order mark to help spreadsheet programs recognize the encoding.
        encoding = "utf-8-sig",
    )

    #Include noise (-1) so that unassigned calls remain visible
    for category in ["call_type", "individual_id", "population"]:
        # Count calls for each cluster-by-label combination; this reveals each cluster's biological composition.
        counts = pd.crosstab(
            results["cluster"],
            results[category], 
        )

        counts.to_csv(
            folder / f"clusters_by_{category}.csv",
            encoding = "utf-8-sig"
        )

    # Summarize each cluster, including the unassigned group, using total calls and distinct label counts.
    cluster_summary = results.groupby("cluster").agg(
        # Count rows, so repeated calls from the same individual each contribute one observation.
        n_calls = ("embedding_file", "size"),
        # Count distinct contributing birds rather than the number of their calls.
        n_individuals = ("individual_id", "nunique"),
        n_populations = ("population", "nunique"),
        n_call_types = ("call_type", "nunique"),
    )
    cluster_summary.to_csv(
        folder / "cluster_summary.csv",
        # Write UTF-8 with a byte-order mark to help spreadsheet programs recognize the encoding.
        encoding = "utf-8-sig",
    )

    # Count distinct assigned cluster IDs while excluding the noise label.
    n_clusters = len(set(labels) - {-1})
    # The mean of this Boolean mask is the proportion of calls left unassigned.
    noise_fraction = float(np.mean(labels ==-1))

    # Record settings and results for the combined experiment-summary CSV.
    summary = {
        "experiment": name,
        "representation": representation,
        "n_calls": len(results),
        "n_features": features.shape[1],
        "pca_retained_variance": retained_variance,
        "min_cluster_size": MIN_CLUSTER_SIZE,
        "min_samples": MIN_SAMPLES,
        "metric": "euclidean",
        "cluster_selection_method": "eom",
        "allow_single_cluster": False,
        "n_clusters": n_clusters,
        "noise_fraction": noise_fraction,
    }

    # Create four panels and automatically adjust spacing for labels and titles.
    fig, axes = plt.subplots(2,2, figsize = (15,11), constrained_layout = True)

    panels = [
        ("cluster", "HDBSCAN cluster"),
        ("call_type", "Call type"),
        ("individual_id", "Individual ID"),
        ("population", "Population"),
    ]

    # Pair each panel in row order with its metadata column and display title.
    for ax, (column, title) in zip(axes.flat, panels):
        plot_categories(
            ax,
            coordinates,
            results[column],
            title
        )

    fig.suptitle(
        f"{name}: {n_clusters}, clusters, "
        f"{noise_fraction:.1%} unassigned\n"
        "Shared PCS display; clustering uses the stated representation"
    )

    # Export the four-panel figure at 180 dots per inch.
    fig.savefig(folder / "pca_overcview.png", dpi = 180)
    # Release the figure after saving so repeated experiments do not accumulate open figures.
    plt.close(fig)

    print(
        f"{name}: {n_clusters} cluster,"
        f"{noise_fraction:.1%} noise, "
        f"{features.shape[1]} features"
    )

    # Return experiment-level results for collection in the combined summary table.
    return summary

def main():
    table = pd.read_csv(
        TABLE_PATH, 
        # Read metadata as text so IDs and population labels remain categorical strings.
        dtype = str,
        # Preserve empty CSV cells as empty strings so the explicit missing-value checks can detect them.
        keep_default_na = False,    
    )

    required = {
        "embedding_file",
        "individual_id",
        "population",
        "call_type",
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

    embeddings = load_embeddings(table)
    summaries = []

    subsets = {
        # Select every call for the full-dataset experiment.
        "all_calls": np.ones(len(table), dtype = bool),
        # Select only C60 calls to explore structure while holding the annotated call type constant.
        "C60": table["call_type"].eq("C60").to_numpy(),
    }

    for subset_name, mask in subsets.items(): 
        # Filter metadata using the same mask as the embeddings and rebuild consecutive row indices.
        subset_table = table.loc[mask].reset_index(drop = True)

        # Skip subsets too small for these density settings or the two-dimensional PCA display.
        if len(subset_table) < max(
            MIN_CLUSTER_SIZE, MIN_SAMPLES, 3
        ):
            print(f"Skipping {subset_name}: too few calls")
            continue

        #Normalize each call vector to unit length
        # Scale each embedding to unit Euclidean length, removing differences in overall vector magnitude.
        normalized = normalize(embeddings[mask], norm = "l2")

        #Fit separately for each subset
        pca = PCA(
            # Choose the component count from the requested retained variance rather than fixing it in advance.
            n_components = PCA_VARIANCE, 
            # Use a full singular-value decomposition to calculate the principal components.
            svd_solver = "full", 
            # Preserve component variance scales instead of rescaling every component to unit variance.
            whiten=False,
        )

        # Learn PCA axes from this subset and project its normalized embeddings into the retained space.
        reduced = pca.fit_transform(normalized)

        #This map is for display only and is shared by both runs.
        coordinates = PCA(
            # Keep exactly two components for plotting; these do not define the clustering feature space.
            n_components = 2, 
            # Use a full singular-value decomposition to calculate the principal components.
            svd_solver = "full", 
            # Preserve component variance scales instead of rescaling every component to unit variance.
            whiten = False,
        ).fit_transform(normalized)

        # Compare direct normalized embeddings with PCA-reduced embeddings using the same density settings.
        for representation, features, variance in [
            ("normalized", normalized, None),
            ( 
                "pca95", 
                reduced, 
                # Record the actual fraction of variance retained, which can slightly exceed the requested threshold.
                float(pca.explained_variance_ratio_.sum()),
            )
        ]:
            # Run clustering and exports for this subset and representation, retaining the same display coordinates.
            summary = run_experiment(
                table = subset_table,
                features = features, 
                coordinates = coordinates, 
                name = f"{subset_name}_{representation}",
                representation = representation, 
                retained_variance = variance,
            )
            summaries.append(summary)
    
    OUTPUT_DIR.mkdir(parents = True, exist_ok = True)
    # Combine the experiment summaries into one CSV for comparing cluster counts and noise fractions.
    pd.DataFrame(summaries).to_csv(
        OUTPUT_DIR / "experiment_summary.csv",
        # Exclude the pandas row index from the exported CSV.
        index = False, 
        encoding ="utf-8-sig",
    )

    print(f"\nResults saved in {OUTPUT_DIR}")

# Run the analysis when this file is executed directly, but not when imported as a module.
if __name__ == "__main__":
    main()