import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load the dataset
try:
    df = pd.read_csv("raw_skills.csv")
except FileNotFoundError:
    print("Error: 'raw_skills.csv' not found!")
    exit()

print("=" * 60)
print("      AI TECH STACK RECOMMENDATION SYSTEM")
print("=" * 60)

# Take user input
user_input = input("\nEnter at least 3 skills (comma-separated): ").strip()

# Split and clean skills
skills = [skill.strip().lower() for skill in user_input.split(",") if skill.strip()]

# Validate input
if len(skills) < 3:
    print("\n❌ Please enter at least 3 skills.")
    exit()

# Convert list back to a single string
user_skills = " ".join(skills)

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
).flatten()

# Add similarity scores
df["Similarity"] = similarity_scores

# Sort recommendations
recommendations = df.sort_values(by="Similarity", ascending=False)

# Display results
print("\n" + "=" * 60)
print("Top 3 Career Recommendations")
print("=" * 60)

top3 = recommendations.head(3)

for i, (_, row) in enumerate(top3.iterrows(), start=1):
    print(f"\n{i}. {row['Role']}")
    print(f"   Match Score     : {row['Similarity'] * 100:.2f}%")
    print(f"   Required Skills : {row['Skills']}")

print("\n" + "=" * 60)
print("Thank you for using the AI Recommendation System!")
print("=" * 60)