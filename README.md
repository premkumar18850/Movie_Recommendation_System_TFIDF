# 🎬 Content-Based Movie Recommendation System 

## Project Overview

This is an end-to-end Data Science project designed to recommend movies to a user based on the content of a film they select. This project demonstrates strong skills in Natural Language Processing (NLP), Machine Learning, Feature Engineering, and Model Deployment.

The model recommends movies that share similar characteristics (plot summary, genres, cast, and director) to the movie selected by the user.

## 🛠️ Technology and Techniques Used

* **Language:** Python
* **Data Science Libraries:** Pandas, NumPy, Scikit-learn
* **Deployment:** Streamlit (deployed locally at `http://localhost:8501`)

### Key Algorithms Implemented:

1.  **Feature Engineering:** Cleaned and processed raw stringified JSON data for features like `cast`, `crew`, `genres`, and `keywords`. Removed white spaces to ensure names are treated as single tokens (e.g., "JamesCameron").
2.  **NLP/Vectorization:** Used **TF-IDF (Term Frequency-Inverse Document Frequency)** to convert the combined text features (the 'soup') into a numerical vector space. This gives higher weight to unique and descriptive words.
3.  **Machine Learning Model:** Employed **Cosine Similarity** to measure the angular distance between movie vectors. A score closer to 1 indicates higher similarity in content.

## ⚙️ How to Run the Application Locally

To run this project, you need to have **Python** (Anaconda recommended) and **Streamlit** installed.

1.  **Clone the Repository:**
    ```bash
    git clone [https://github.com/premkumar18850/Movie_Recommendation_System_TFIDF.git](https://github.com/premkumar18850/Movie_Recommendation_System_TFIDF.git)
    cd Movie_Recommendation_System_TFIDF
    ```

2.  **Install Dependencies:**
    ```bash
    pip install streamlit pandas scikit-learn
    ```

3.  **Run the Web Application:**
    ```bash
    python -m streamlit run app.py
    ```

4.  The application will open automatically in your browser at `http://localhost:8501`.

## 📈 Future Enhancements

* **Hybrid Recommendation:** Implement a Collaborative Filtering component to improve recommendation accuracy by incorporating user rating data.
* **Improved Weighting:** Apply weighted averages to factor in popular movies/high ratings.
