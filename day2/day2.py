import chromadb

chroma_client = chromadb.Client()
collection = chroma_client.create_collection("my_collection")

documents = [
    "The coffee shop on the corner serves the best espresso in town",
    "She packed her suitcase for a trip to the mountains",
    "The old library smelled of dust and aging paper",
    "He fixed the leaky faucet in the kitchen last weekend",
    "A gentle breeze drifted through the open window",
    "The stock market saw a sharp decline after the announcement",
    "Children played soccer in the park until sunset",
    "The chef added a made a burger at the night",
    "Scientists discovered a new species of frog in the rainforest",
    "The marathon runner trained for six months before the race",
    "Her favorite novel was lying open on the nightstand",
    "The mechanic replaced the car's worn-out brake pads",
    "Thunder rumbled in the distance as the storm approached",
    "The startup raised funding to expand into new markets",
    "He learned to play the guitar during the summer break",
    "The museum unveiled a new exhibit on ancient Egypt",
    "A flock of geese flew south as winter approached",
    "The bakery's fresh bread sold out within an hour",
    "She studied all night for her chemistry final exam",
    "The hikers reached the summit just before noon"
]

ids = [f"id{i+1}" for i in range(len(documents))]

collection.add(
    ids=ids,
    documents=documents
)

results = collection.query(
    query_texts=["The chef added a pinch of saffron to the simmering rice"]
)

print(results)