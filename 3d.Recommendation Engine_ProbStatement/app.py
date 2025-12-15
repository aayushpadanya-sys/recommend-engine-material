from flask import Flask, render_template, request
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

# Global variables
tfidf = None
cosine_sim_matrix = None
games_data = None
game_index = None

def prepare_model(file_path):
    global tfidf, cosine_sim_matrix, games_data, game_index
    games_data = pd.read_csv(file_path, encoding="utf8").drop_duplicates(subset="game").reset_index(drop=True)
    
    # TF-IDF Vectorization
    tfidf = TfidfVectorizer(stop_words="english")
    tfidf_matrix = tfidf.fit_transform(games_data["game"])
    
    # Cosine similarity
    cosine_sim_matrix = cosine_similarity(tfidf_matrix, tfidf_matrix)
    
    # Game index mapping
    game_index = pd.Series(games_data.index, index=games_data["game"]).drop_duplicates()

def get_recommendations(game_name, topN=5):
    if game_name not in game_index:
        return pd.DataFrame({"Game Name": ["Not Found"], "Similarity Score": [0]})
    
    idx = game_index[game_name]
    similarity_scores = list(enumerate(cosine_sim_matrix[idx]))
    similarity_scores = sorted(similarity_scores, key=lambda x: x[1], reverse=True)[1:topN+1]

    game_indices = [i[0] for i in similarity_scores]
    scores = [i[1] for i in similarity_scores]

    # Force correct column order and types
    recommendations = pd.DataFrame({
        "Game Name": games_data.loc[game_indices, "game"].astype(str).values,
        "Similarity Score": [round(s, 6) for s in scores]  # round for clean display
    })[["Game Name", "Similarity Score"]]

    return recommendations


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        sql_username = request.form.get("sql_username")
        sql_password = request.form.get("sql_password")
        uploaded_file = request.files.get("dataset_file")
        game_name = request.form.get("game_name")
        topN = int(request.form.get("topN"))

        if uploaded_file:
            file_path = "uploaded_dataset.csv"
            uploaded_file.save(file_path)
            prepare_model(file_path)
            recommendations = get_recommendations(game_name, topN)
            
            return render_template(
                "data.html",
                username=sql_username,
                password=sql_password,
                game_name=game_name,
                recommendations=recommendations.to_dict(orient='records')  # <-- pass as list of dicts

            )
    return render_template("index.html")

if __name__ == "__main__":
    app.run(debug=True)
