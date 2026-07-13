# AI Recommendation Logic

A simple AI-powered recommendation system that suggests suitable technology careers based on a user's skills using TF-IDF Vectorization and Cosine Similarity.

## Features

- Accepts user skills as input
- Uses TF-IDF Vectorization
- Calculates Cosine Similarity
- Recommends Top 3 matching careers
- Displays match percentage and required skills

## Technologies Used

- Python
- Pandas
- Scikit-learn

## Project Structure

```
AI-Recommendation-Logic/
│── app.py
│── raw_skills.csv
│── requirements.txt
│── README.md
│── .gitignore
```

## Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/AI-Recommendation-Logic.git
```

Move into the project folder:

```bash
cd AI-Recommendation-Logic
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
python app.py
```

## Example

Input:

```
Python, SQL, Machine Learning
```

Output:

```
1. Data Scientist
2. Machine Learning Engineer
3. AI Engineer
```

## Recommendation Technique

This project uses:

- TF-IDF Vectorization
- Cosine Similarity

to compare the user's skills with predefined career skill sets and recommend the most relevant roles.

## Author

Papagari Laxmi Kanth Reddy