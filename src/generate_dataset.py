import pandas as pd
import random
import os

random.seed(42)

POSITIVE = [
    "This product is absolutely amazing! Love every feature.",
    "Incredible service, exceeded all my expectations!",
    "Best purchase I've made this year. Highly recommended!",
    "Outstanding quality and fast delivery. Very happy!",
    "Great experience overall. Will definitely buy again.",
    "Superb customer support. They resolved everything quickly.",
    "Five stars! Couldn't be happier with my purchase.",
    "Amazing quality! Far better than I expected.",
    "This brand never disappoints. Absolutely love it.",
    "I'm blown away by how good this is. 10 out of 10!",
]

NEGATIVE = [
    "Terrible product. Broke after just two days of use.",
    "Worst experience ever. Never buying from this brand again.",
    "Pathetic customer service. They ignored my complaint!",
    "Complete waste of money. Very disappointed.",
    "The product stopped working after a week. Awful!",
    "Delayed delivery and damaged packaging. Unacceptable!",
    "Very poor quality. Fell apart immediately.",
    "I'm extremely unhappy with this purchase. Total scam.",
    "The app keeps crashing. Totally unusable!",
    "Horrible! My order was lost and nobody helped.",
]

NEUTRAL = [
    "The package arrived on time. Nothing special.",
    "It does what it says. Average product overall.",
    "Product is okay. Neither good nor bad.",
    "Delivery was normal. The item works as expected.",
    "Standard product. No major issues or surprises.",
    "Average experience. Product is fine for the price.",
    "Works as described. Not exceptional but acceptable.",
    "The app functions correctly. Just a basic tool.",
    "Received the item. It matches the description.",
    "Nothing exciting but it gets the job done.",
]

def generate_dataset(n=600, save_path="data/social_media_data.csv"):
    texts, labels = [], []
    per_class = n // 3

    for _ in range(per_class):
        texts.append(random.choice(POSITIVE))
        labels.append("positive")
    for _ in range(per_class):
        texts.append(random.choice(NEGATIVE))
        labels.append("negative")
    for _ in range(per_class):
        texts.append(random.choice(NEUTRAL))
        labels.append("neutral")

    combined = list(zip(texts, labels))
    random.shuffle(combined)
    texts, labels = zip(*combined)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    df = pd.DataFrame({"text": texts, "sentiment": labels})
    df.to_csv(save_path, index=False)
    print(f"Dataset saved to {save_path} with {len(df)} rows.")
    print(df["sentiment"].value_counts())

if __name__ == "__main__":
    generate_dataset()