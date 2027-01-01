from mongodb_connection import (
    client,
    db,
    dsa_collection,
    test_mongodb_connection
)
if __name__ == "__main__":
    print("=" * 40)
    print("AI TUTOR - MONGODB CONNECTION TEST")
    print("=" * 40)
    if test_mongodb_connection():
        print("\nAvailable collections:")
        collections = db.list_collection_names()
        for collection in collections:
            print("-", collection)
        print(
            "\nCurrent DSA records:",
            dsa_collection.count_documents({})
        )
    client.close()
