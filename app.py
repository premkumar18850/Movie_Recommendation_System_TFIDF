import pandas as pd
import ast
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --- 1. DATA LOADING AND CLEANING FUNCTIONS ---

# Use Streamlit's cache to load data only once (speeds up the app)
@st.cache_data
def load_and_clean_data():
    # Load dataframes
    movies_df = pd.read_csv('tmdb_5000_movies.csv')
    credits_df = pd.read_csv('tmdb_5000_credits.csv')
    
    # Merge on title and select necessary columns
    df = movies_df.merge(credits_df, on='title')
    df = df[['id', 'title', 'genres', 'keywords', 'overview', 'cast', 'crew']]
    
    # Drop rows where 'overview' is missing
    df.dropna(subset=['overview'], inplace=True)
    
    # Functions for processing stringified JSON columns
    def convert(obj):
        L = []
        for i in ast.literal_eval(obj):
            L.append(i['name'])
        return L

    def convert3(obj):
        L = []
        counter = 0
        for i in ast.literal_eval(obj):
            if counter != 3:
                L.append(i['name'])
                counter += 1
            else:
                break
        return L

    def fetch_director(obj):
        L = []
        for i in ast.literal_eval(obj):
            if i['job'] == 'Director':
                L.append(i['name'])
                break
        return L

    def remove_space(L):
        if isinstance(L, list):
            return [i.replace(" ", "") for i in L]
        else:
            return [L.replace(" ", "")]

    # Apply all cleaning steps
    df['genres'] = df['genres'].apply(convert)
    df['keywords'] = df['keywords'].apply(convert)
    df['cast'] = df['cast'].apply(convert3)
    df['crew'] = df['crew'].apply(fetch_director)

    df['cast'] = df['cast'].apply(remove_space)
    df['crew'] = df['crew'].apply(remove_space)
    df['genres'] = df['genres'].apply(remove_space)
    df['keywords'] = df['keywords'].apply(remove_space)
    
    # Function to create the single "soup" string
    def create_soup(features):
        genres_str = ' '.join(features['genres'])
        keywords_str = ' '.join(features['keywords'])
        cast_str = ' '.join(features['cast'])
        crew_str = ' '.join(features['crew'])
        # Add the overview (plot summary)
        return f"{genres_str} {keywords_str} {cast_str} {crew_str} {features['overview']}"

    df['soup'] = df.apply(create_soup, axis=1)
    
    return df

df = load_and_clean_data()


# --- 2. VECTORIZATION AND SIMILARITY CALCULATION ---

@st.cache_data
def calculate_similarity(data):
    # TF-IDF Vectorization
    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(data['soup'])
    
    # Cosine Similarity Calculation
    cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
    return cosine_sim

cosine_sim = calculate_similarity(df)

# Prepare mapping for the recommendation function
indices = pd.Series(df.index, index=df['title']).drop_duplicates()


# --- 3. THE RECOMMENDATION FUNCTION ---

def get_recommendations(title, cosine_sim=cosine_sim, indices=indices):
    try:
        # Get the index of the movie
        idx = indices[title]
        
        # Get the similarity scores for that movie
        sim_scores = list(enumerate(cosine_sim[idx]))

        # Sort the movies based on the similarity scores
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)

        # Get the scores of the 10 most similar movies (excluding the movie itself at index 0)
        sim_scores = sim_scores[1:11]

        # Get the movie indices and return the titles
        movie_indices = [i[0] for i in sim_scores]
        return df['title'].iloc[movie_indices]
    except:
        return ["Movie not found in database. Please check spelling."]


# --- 4. STREAMLIT WEB APP INTERFACE ---

st.set_page_config(layout="wide")
st.title('🎬 Content-Based Movie Recommender System')
st.markdown('### A Data Science Project using TF-IDF and Cosine Similarity')
st.caption('This model recommends movies based on the similarity of their plot, cast, crew, and genres.')

# Create a sidebar for instructions
with st.sidebar:
    st.header("Project Instructions")
    st.markdown("""
    1. **Select a Movie** from the dropdown list.
    2. Click **'Show Recommendations'**.
    3. The app will use the TF-IDF matrix and Cosine Similarity to find the 10 most similar movies based on content.
    """)

# Main Content: Dropdown selector
movie_list = df['title'].values
selected_movie = st.selectbox(
    "Select a movie to get recommendations:",
    movie_list
)

# Display the recommendations when the button is clicked
if st.button('Show Recommendations'):
    st.subheader(f"Top 10 Movies Recommended for '{selected_movie}':")
    recommendations = get_recommendations(selected_movie)
    
    # Display the results as a list
    if isinstance(recommendations, list):
        st.error(recommendations[0])
    else:
        for i, title in enumerate(recommendations, 1):
            st.success(f"**{i}.** {title}")

    # Optional: Show the input movie's plot summary for context
    st.subheader("Input Movie Plot Summary:")
    overview = df[df['title'] == selected_movie]['overview'].iloc[0]
    st.info(overview)