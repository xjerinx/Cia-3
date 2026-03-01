import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
anime = pd.read_csv("data/anime.csv")

print("Shape:", anime.shape)
print(anime.head())
print(anime.info())

# 1) Rating Distribution
plt.figure(figsize=(8,5))
sns.histplot(anime["rating"].dropna(), bins=20, kde=True)
plt.title("Distribution of Anime Ratings")
plt.xlabel("Rating")
plt.ylabel("Count")
plt.show()

# 2) Top 10 Most Popular Anime (by members)
top_members = anime.sort_values("members", ascending=False).head(10)

plt.figure(figsize=(10,6))
sns.barplot(x="members", y="name", data=top_members)
plt.title("Top 10 Most Popular Anime (by Members)")
plt.xlabel("Members")
plt.ylabel("Anime Name")
plt.show()

# 3) Anime Type Distribution
plt.figure(figsize=(8,5))
sns.countplot(x="type", data=anime)
plt.title("Anime Type Distribution")
plt.xticks(rotation=45)
plt.show()

# 4) Episodes vs Rating (clean episodes)
anime["episodes"] = pd.to_numeric(anime["episodes"], errors="coerce")

plt.figure(figsize=(8,5))
sns.scatterplot(x="episodes", y="rating", data=anime)
plt.title("Episodes vs Rating")
plt.xlabel("Episodes")
plt.ylabel("Rating")
plt.show()