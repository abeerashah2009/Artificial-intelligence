import random
import pandas as pd

random.seed(42)
pos_words = ["great", "excellent", "wonderful", "amazing", "brilliant", "enjoyable", "fantastic", "touching"]
neg_words = ["terrible", "awful", "boring", "dull", "horrible", "disappointing", "weak", "messy"]
neutral = ["movie", "film", "plot", "acting", "story", "ending", "cast", "scenes", "director", "music"]
templates = [
    "<br />The {n1} was {a} and the {n2} was {b}!",
    "I found the {n1} {a}, really {b}.",
    "A {a} {n1} with a {b} {n2}."
]

rows = []
for label, words, other in (("positive", pos_words, neg_words), ("negative", neg_words, pos_words)):
    for _ in range(200):
        a = random.choice(words)
        b = random.choice(other) if random.random() < 0.2 else random.choice(words)
        t = random.choice(templates)
        rows.append({
            "review": t.format(n1=random.choice(neutral), n2=random.choice(neutral), a=a, b=b),
            "sentiment": label
        })

pd.DataFrame(rows).sample(frac=1, random_state=42).to_csv("reviews.csv", index=False)
print("Dataset created: 400 reviews")
