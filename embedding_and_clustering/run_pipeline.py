import embedding_and_clustering.embeddings_extraction as embeddings_extraction
import embedding_and_clustering.metadata_csv_creation as metadata_csv_creation
import embedding_and_clustering.cosine_sim as cosine_sim
import embedding_and_clustering.hdbscan as hdbscan

def main():
    embeddings_extraction.main()
    metadata_csv_creation.main()
    cosine_sim.main()
    # hdbscan.main()

if __name__ == "__main__":
    main()