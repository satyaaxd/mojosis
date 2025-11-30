from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams
# Remove these imports as they are no longer needed:
# from qdrant_client.http.models import OptimizersConfig, WalConfig, HnswConfig 

# Connect to Qdrant running on localhost
client = QdrantClient(host="localhost", port=6333)

# Define the parameters for the collection
vectors_config = VectorParams(
    size=384,
    distance=Distance.COSINE
)

# Create or recreate the "study_materials" collection
client.recreate_collection(
    collection_name="study_materials",
    vectors_config=vectors_config,
    # REMOVED: optimizers_config and hnsw_config
)

# Verify creation (optional check)
collection_info = client.get_collection(collection_name="study_materials")
print(f"Collection 'study_materials' created successfully!")
print(f"Vector size: {collection_info.config.params.vectors.size}")
print(f"Distance metric: {collection_info.config.params.vectors.distance}")
