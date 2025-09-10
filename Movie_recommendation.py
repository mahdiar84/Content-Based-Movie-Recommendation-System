import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ===============================
# Load dataset
# ===============================
df = pd.read_csv(r"C:\Users\saraye tel\OneDrive\Desktop\ARCH_Roadmap\Datasets\Content-Based Movie Recommendation System\movies.csv")

# ===============================
# Preprocess genres
# ===============================
# Replace '|' with space and lowercase genres
df["Cleaned_Genres"] = df["genres"].str.replace("|", " ", regex=False).str.lower()

# ===============================
# Convert genres to numeric features using TF-IDF
# ===============================
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df["Cleaned_Genres"])

# ===============================
# Compute similarity matrix (cosine similarity)
# ===============================
cosine_sim = cosine_similarity(X, X)

# ===============================
# Recommendation functions
# ===============================
def get_recommendations(title, cosine_sim=cosine_sim):
    """Return top 5 similar movies based on cosine similarity."""
    if title not in df['title'].values:
        return []
    
    idx = df.index[df['title'] == title].tolist()[0]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:6]  # Top 5 recommendations (skip itself)
    movie_indices = [i[0] for i in sim_scores]
    return df['title'].iloc[movie_indices].tolist()

def recommend_movies(movie_title):
    """Pretty print the recommendations."""
    recommendations = get_recommendations(movie_title)
    if not recommendations:
        print(f"Movie '{movie_title}' not found in the database.")
    else:
        print(f"\nMovies similar to '{movie_title}':")
        for i, movie in enumerate(recommendations, start=1):
            print(f"{i}. {movie}")

# ===============================
# Test recommender
# ===============================
recommend_movies("Toy Story (1995)")
recommend_movies("Jumanji (1995)")

# ===============================
# Export Recommendations to CSV
# ===============================
sample_movies = ["Toy Story (1995)", "Jumanji (1995)", "Heat (1995)"]
export_data = []

for movie in sample_movies:
    recs = get_recommendations(movie)
    if recs:
        for rec in recs:
            export_data.append({"Movie": movie, "Recommended": rec})

# Save as CSV
export_df = pd.DataFrame(export_data)
export_df.to_csv("recommendations.csv", index=False)
print("\nRecommendations exported to 'recommendations.csv'")

# ===============================
# Visualize similarity (subset of movies)
# ===============================
sample_sim = cosine_sim[:20, :20]
sample_titles = df['title'].iloc[:20]

plt.figure(figsize=(12, 10))
sns.heatmap(sample_sim, cmap='coolwarm', xticklabels=sample_titles, yticklabels=sample_titles)
plt.title('Cosine Similarity (Sample of 20 Movies)')
plt.xticks(rotation=90)
plt.tight_layout()
plt.show()