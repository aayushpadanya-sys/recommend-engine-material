# 🎮 Video Game Recommendation Engine

## 📌 Business Problem
Users often struggle to find video games similar to the ones they already enjoy, leading to poor user experience and irrelevant recommendations.

## 🎯 Business Objective
To build a recommendation system that suggests **top similar video games** based on user-selected games.

## ⚠️ Business Constraints
- Reduce wrong or irrelevant recommendations
- Ensure fast and accurate similarity computation


## 🧠 Solution Approach
This project implements a **content-based recommendation system** using:
- **TF-IDF Vectorization** to convert game titles into numerical form
- **Cosine Similarity** to measure similarity between games
- **Flask Web Application** for deployment and user interaction



## 🛠 Tech Stack
- Python  
- Pandas  
- Scikit-learn  
- Flask  
- HTML, CSS (Bootstrap)



## 📂 Project Structure
3D.RECOMMENDATION_ENGINE
│
├─ app.py
├─ Recommendation_game_engine.py
│
├─ templates/
│ ├─ index.html
│ └─ data.html
│
├─ data/
│ ├─ game.csv # Input dataset
│ └─ gameRecomend.csv # Final top-N recommendations
│
└─ README.md



## 🚀 How to Run the Project

1. Clone the repository or download the project  
2. Install required libraries:
pip install pandas scikit-learn flask joblib

markdown
Copy code

3. Run the Flask app:
python app.py

css
Copy code

4. Open browser and go to:
http://127.0.0.1:5000/



## 📊 Output
- User enters a game name  
- System recommends **Top-N similar games**  
- Results are displayed in a **tabular format**  
- Output is also saved as `gameRecomend.csv`

---

## 💡 Business Impact
- Improves user engagement  
- Reduces cost of irrelevant recommendations  
- Provides fast and accurate game suggestions  

---

## 📌 Future Enhancements
- Add genre-based recommendations  
- Include user ratings and collaborative filtering  
- Deploy on cloud (AWS / Azure / Heroku)

---

## 👤 Author
**Ayush**