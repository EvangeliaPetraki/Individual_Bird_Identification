from pathlib import Path
from collections import defaultdict
import csv

from pipeline_config import (
    PROJECT_DIR,
    EMBEDDINGS_DIR,
    ANALYSIS_DIR,
)

METADATA_PATH = PROJECT_DIR / "Data" / "Metadata.csv"
MANIFEST_PATH = EMBEDDINGS_DIR / "metadata.csv"
OUTPUT_DIR = ANALYSIS_DIR


# PROJECT_DIR = Path(__file__).resolve().parent

# METADATA_PATH = PROJECT_DIR / "Data" / "Metadata.csv"
# EMBEDDINGS_DIR = PROJECT_DIR / "Call_Embeddings"
# MANIFEST_PATH = EMBEDDINGS_DIR / "metadata.csv"

# OUTPUT_DIR = PROJECT_DIR / "Analysis"


def main():
    # Read population and recording metadata.
    with METADATA_PATH.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        reader = csv.DictReader(file, delimiter=";")

        metadata_by_id = {}

        for row in reader:
            individual_id = row["ID"].strip()

            if individual_id in metadata_by_id:
                raise ValueError(
                    f"Duplicate ID in Metadata.csv: {individual_id}"
                )

            metadata_by_id[individual_id] = row

    # Read the table linking embeddings to annotated calls.
    with MANIFEST_PATH.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        reader = csv.DictReader(file)
        manifest_columns = list(reader.fieldnames or [])
        calls = list(reader)

    if not calls:
        raise ValueError("The embedding manifest contains no calls.")

    analysis_rows = []
    coverage = defaultdict(lambda: {"n_calls": 0, "individuals": set()})

    for call in calls:
        individual_id = call["individual_id"].strip()
        call_type = call["call_type"].strip()

        if individual_id not in metadata_by_id:
            raise ValueError(
                f"No population metadata for {individual_id}"
            )

        metadata = metadata_by_id[individual_id]
        population = metadata["Population"].strip()

        if not call_type or not population:
            raise ValueError(
                f"Missing call type or population for "
                f"{individual_id}, selection {call['selection']}"
            )

        embedding_path = EMBEDDINGS_DIR / call["embedding_file"]

        if not embedding_path.is_file():
            raise FileNotFoundError(
                f"Embedding not found: {embedding_path}"
            )

        # Preserve the original manifest fields and add metadata.
        analysis_row = dict(call)
        analysis_row.update({
            "individual_id": individual_id,
            "call_type": call_type,
            "population": population,
            "recording_date": metadata["Date"].strip(),
            "recorder": metadata["Recorder"].strip(),
            "x": metadata["X"].strip(),
            "y": metadata["Y"].strip(),
        })
        analysis_rows.append(analysis_row)

        # Count calls and unique individuals in each combination.
        group = coverage[(call_type, population)]
        group["n_calls"] += 1
        group["individuals"].add(individual_id)

    # Include zero counts for combinations absent from the dataset.
    call_types = sorted(
        {row["call_type"] for row in analysis_rows},
        key=lambda label: (
            int(label[1:]) if label[1:].isdigit() else float("inf"),
            label,
        ),
    )

    populations = sorted(
        {row["population"] for row in analysis_rows},
        key=lambda label: (
            int(label) if label.isdigit() else float("inf"),
            label,
        ),
    )

    coverage_rows = []

    for call_type in call_types:
        for population in populations:
            group = coverage.get((call_type, population))

            coverage_rows.append({
                "call_type": call_type,
                "population": population,
                "n_calls": group["n_calls"] if group else 0,
                "n_individuals": (
                    len(group["individuals"]) if group else 0
                ),
            })

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    analysis_path = OUTPUT_DIR / "analysis_table.csv"
    coverage_path = OUTPUT_DIR / "call_type_coverage.csv"

    added_columns = [
        "population",
        "recording_date",
        "recorder",
        "x",
        "y",
    ]
    analysis_columns = manifest_columns + [
        column for column in added_columns
        if column not in manifest_columns
    ]

    with analysis_path.open(
        "w", encoding="utf-8-sig", newline=""
    ) as file:
        writer = csv.DictWriter(file, fieldnames=analysis_columns)
        writer.writeheader()
        writer.writerows(analysis_rows)

    with coverage_path.open(
        "w", encoding="utf-8-sig", newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "call_type",
                "population",
                "n_calls",
                "n_individuals",
            ],
        )
        writer.writeheader()
        writer.writerows(coverage_rows)

    # Wide tables: one row per call type, one column per population.
    population_columns = [f"population_{p}" for p in populations]
    matrix_columns = ["call_type"] + population_columns
    calls_matrix = []
    individuals_matrix = []
    summary_rows = []

    for call_type in call_types:
        calls_row = {"call_type": call_type}
        individuals_row = {"call_type": call_type}
        all_individuals = set()
        represented_populations = []
        populations_with_multiple_individuals = 0
        total_calls = 0

        for population, column in zip(populations, population_columns):
            group = coverage.get((call_type, population))
            n_calls = group["n_calls"] if group else 0
            individuals = group["individuals"] if group else set()
            calls_row[column] = n_calls
            individuals_row[column] = len(individuals)
            total_calls += n_calls
            all_individuals.update(individuals)

            if n_calls:
                represented_populations.append(population)
            if len(individuals) >= 2:
                populations_with_multiple_individuals += 1

        calls_matrix.append(calls_row)
        individuals_matrix.append(individuals_row)
        summary_rows.append({
            "call_type": call_type,
            "n_calls": total_calls,
            "n_individuals": len(all_individuals),
            "n_populations": len(represented_populations),
            "n_populations_with_2plus_individuals": (
                populations_with_multiple_individuals
            ),
            "population_ids": ";".join(represented_populations),
        })

    # Put broadly represented types first; numeric call-type order breaks ties.
    summary_rows.sort(
        key=lambda row: (
            -row["n_populations"],
            -row["n_individuals"],
            -row["n_calls"],
        )
    )

    presentation_tables = [
        ("call_counts_by_population.csv", matrix_columns, calls_matrix),
        ("individual_counts_by_population.csv", matrix_columns, individuals_matrix),
        (
            "call_type_summary.csv",
            [
                "call_type", "n_calls", "n_individuals", "n_populations",
                "n_populations_with_2plus_individuals", "population_ids",
            ],
            summary_rows,
        ),
    ]

    for filename, columns, rows in presentation_tables:
        path = OUTPUT_DIR / filename
        with path.open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
        print(f"Saved: {path}")

    print(f"Calls: {len(analysis_rows)}")
    print(
        "Individuals:",
        len({row["individual_id"] for row in analysis_rows}),
    )
    print(f"Call types: {len(call_types)}")
    print(f"Populations: {len(populations)}")
    print(f"\nSaved: {analysis_path}")
    print(f"Saved: {coverage_path}")


if __name__ == "__main__":
    main()
