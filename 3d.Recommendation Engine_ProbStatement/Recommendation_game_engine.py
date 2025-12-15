''' Buisness Problem :- to Find the video games recommendation which games 
are playing most and similar to that games we need to reccomend the games

Business Objective :- Achieve Top Games recommendation
Business Constraints :- Reduce the Wrong Recommendation Games

Goal is to give the recomendation for that particular game that are similar 
to that game '''

# ===================== RECOMMENDATION ENGINE =====================

import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load dataset
games_data = pd.read_csv(r"C:\Users\Aayush\Desktop\3d.Recommendation Engine_ProbStatement\game.csv",encoding="utf8")

######################################### ANALYSIS TO SELECT ##################################################

# Select seed game per user
seed_games = (
    games_data
    .sort_values(["userId", "rating"], ascending=[True, False])
    .groupby("userId")
    .first()
    .reset_index().head(10)
)

seed_games = seed_games[["userId", "game", "rating"]]

# printing the values
print("SEED GAMES:",seed_games)

#################################################################################################################


games_data = games_data.drop_duplicates(subset="game").reset_index(drop=True)
print(games_data)


# TF-IDF Vectorization
tfidf = TfidfVectorizer(stop_words="english")
tfidf_matrix = tfidf.fit_transform(games_data["game"])

# Save & reload model (optional, production practice)
joblib.dump(tfidf, "tfidf_model.pkl")
tfidf = joblib.load("tfidf_model.pkl")
tfidf_matrix = tfidf.transform(games_data["game"])

# Cosine similarity matrix
cosine_sim_matrix = cosine_similarity(tfidf_matrix, tfidf_matrix)

# game index mapping
game_index = pd.Series(
    games_data.index,
    index=games_data["game"]
).drop_duplicates()

# Recommendation function
def get_recommendations(game_name, topN=5):
    idx = game_index[game_name]
    similarity_scores = list(enumerate(cosine_sim_matrix[idx]))
    similarity_scores = sorted(
        similarity_scores,
        key=lambda x: x[1],
        reverse=True
    )[1:topN+1]

    game_indices = [i[0] for i in similarity_scores]
    scores = [i[1] for i in similarity_scores]

    return pd.DataFrame({
        "Game Name": games_data.loc[game_indices, "game"].values,
        "Similarity Score": scores
    })

# Example
recommend  = (get_recommendations("Tony Hawk's Pro Skater 2", topN=10))
print(recommend)


# now saving the recommended data 
recommend.to_csv(r"C:\Users\Aayush\Desktop\3d.Recommendation Engine_ProbStatement\gameRecomend.csv",index=False)

''' benefits/impact of the solution :- here we selected the "Tony Hawk's Pro Skater 2" and from
this game name we find the recommend that are the similar to the "Tony Hawk's Pro Skater 2" 
we get the recommendation and by seeing it will reduce the cost efficiency and provide
the top recommendation that are similar to this game :- "Tony Hawk's Pro Skater 2"
it will give best recommendation and solve the business problem  '''



# ================================================================






