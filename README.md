# 🎬 Content-Based Movie Recommendation System

## 📌 Project Overview
This project implements a **Content-Based Recommendation System** using the **MovieLens Dataset**.  
The system recommends movies similar to a given movie based on **genre similarity**.  

The workflow:
- Preprocess movie genres
- Convert text features to numeric vectors using **TF-IDF**
- Compute similarity with **Cosine Similarity**
- Recommend top 5 similar movies
- Visualize similarity matrix
- Export recommendations to CSV

---

## ⚙️ Tech Stack
- **Python**
- **Libraries:** Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn

---

## 📂 Dataset
- Dataset: [MovieLens Dataset](https://grouplens.org/datasets/movielens/)  
- Used `movies.csv` containing:
  - `movieId`
  - `title`
  - `genres`

---

## 🔑 Steps
1. **Preprocessing:**  
   - Clean genres (replace `|` with spaces, lowercase text).  

2. **Feature Extraction:**  
   - Apply **TF-IDF Vectorization** to genres.  

3. **Similarity Calculation:**  
   - Compute **Cosine Similarity** between movies.  

4. **Recommendation Function:**  
   - Input a movie title → Output top 5 similar movies.  

5. **Visualization:**  
   - Plot a similarity heatmap for a sample of movies.  

6. **CSV Export:**  
   - Save recommendations into `recommendations.csv`.  

---

## 🧠 Example
```text
Movies similar to 'Toy Story (1995)':
1. Toy Story 2 (1999)
2. A Bug's Life (1998)
3. Monsters, Inc. (2001)
4. Finding Nemo (2003)
5. Shrek (2001)

📌 Future Improvements

Include movie descriptions, cast, or tags for richer recommendations

Extend to Collaborative Filtering or a Hybrid Recommender

Deploy as a web app (Flask/Streamlit)

✨ Author

Developed by Mahdiar — exploring AI, ML, and Recommendation Systems
