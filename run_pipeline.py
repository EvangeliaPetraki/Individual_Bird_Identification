import embeddings_extraction
import metadata_csv_creation
import cosine_sim
import hdbscan

def main():
    embeddings_extraction.main()
    metadata_csv_creation.main()
    cosine_sim.main()
    # hdbscan.main()

if __name__ == "__main__":
    main()