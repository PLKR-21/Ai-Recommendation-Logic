import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load the dataset
df = pd.read_csv("raw_skills.csv")

print("=" * 50)
print("      AI TECH STACK RECOMMENDATION SYSTEM")
print("=" * 50)

# Take user input
user_input = input("\nEnter at least 3 skills (comma-separated):\n")

# Clean the input
user_skills = user_input.strip()

# Combine dataset skills with user skills
documents = df["Skills"].tolist()
documents.append(user_skills)

# Convert text into TF-IDF vectors
vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(documents)

# Compute cosine similarity
similarity_scores = cosine_similarity(
    tfidf_matrix[-1],
    tfidf_matrix[:-1]
)

# Add similarity scores to dataframe
df["Similarity"] = similarity_scores.flatten()

# Sort recommendations based on similarity
recommendations = df.sort_values(
    by="Similarity",
    ascending=False
)

# Display Top 3 Recommendations
print("\nTop 3 Career Recommendations")
print("-" * 50)

top3 = recommendations.head(3)

for i, (_, row) in enumerate(top3.iterrows(), start=1):
    print(f"\n{i}. {row['Role']}")
    print(f"Match Score : {row['Similarity'] * 100:.2f}%")
    print(f"Required Skills : {row['Skills']}")

print("\n" + "=" * 50)
print("Thank you for using the AI Recommendation System!")
print("=" * 50)