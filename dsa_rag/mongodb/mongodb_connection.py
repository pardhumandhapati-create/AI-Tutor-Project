from pymongo import MongoClient
# Local MongoDB connection URL
MONGODB_URL = "mongodb://localhost:27017"
# Database name
DATABASE_NAME = "ai_tutor"
# Establish MongoDB connection
client = MongoClient(
    MONGODB_URL,
    serverSelectionTimeoutMS=5000
)
# Select AI Tutor database
db = client[DATABASE_NAME]
# Select DSA records collection
dsa_collection = db["dsa_records"]
def test_mongodb_connection():
    try:
        # Check whether MongoDB server is reachable
        client.admin.command("ping")
        print("MongoDB connection successful!")
        print("Database:", DATABASE_NAME)
        print("Collection: dsa_records")
        return True
    except Exception as error:
        print("MongoDB connection failed!")
        print("Error:", error)
        return False
