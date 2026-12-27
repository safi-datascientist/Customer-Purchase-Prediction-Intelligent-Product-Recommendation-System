import os
import compress_pickle

INPUT_FILE = "customer_purchase_recommendation.pkl"
OUTPUT_FILE = "customer_purchase_recommendation.pkl.gz"

print(f"Original file size: {os.path.getsize(INPUT_FILE) / (1024 * 1024):.2f} MB")

# Load the existing pickle
with open(INPUT_FILE, "rb") as f:
    import pickle
    model = pickle.load(f)

# Save using gzip compression
compress_pickle.dump(
    model,
    OUTPUT_FILE,
    compression="gzip"
)

compressed_size = os.path.getsize(OUTPUT_FILE) / (1024 * 1024)

print(f"Compressed file size: {compressed_size:.2f} MB")
print(f"Saved as: {OUTPUT_FILE}")