import pandas as pd

# Tiny dataset
data = {
    "text": [
        "Win a free iPhone now!",
        "Hi, are we meeting tomorrow?",
        "Congratulations! You have won $1000!",
        "Don't forget the assignment due date."
    ],
    "label": ["spam", "ham", "spam", "ham"]
}

df = pd.DataFrame(data)
df.to_csv("spam.csv", index=False)
print("spam.csv created in current folder")