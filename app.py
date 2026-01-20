from flask import Flask, render_template, request
import pandas as pd
import numpy as np
import pickle
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

# -----------------------------
# Load model, encoders, datasets
# -----------------------------
features = [
    'Name_x',
    'State',
    'Type',
    'BestTimeToVisit',
    'Preferences',
    'Gender',
    'NumberOfAdults',
    'NumberOfChildren'
]

model = pickle.load(open('model.pkl', 'rb'))
label_encoders = pickle.load(open('label_encoders.pkl', 'rb'))

destinations_df = pd.read_csv('Expanded_Destinations.csv')
final_df = pd.read_csv('final_df.csv')
userhistory_df = pd.read_csv('Final_Updated_Expanded_UserHistory.csv')

# --------------------------------
# Collaborative Filtering Setup
# --------------------------------
user_item_matrix = userhistory_df.pivot(
    index='UserID',
    columns='DestinationID',
    values='ExperienceRating'
).fillna(0)

user_similarity = cosine_similarity(user_item_matrix)

def collaborative_recommend(user_id):
    user_id = int(user_id)
    similar_users = user_similarity[user_id - 1]
    similar_users_idx = np.argsort(similar_users)[::-1][1:6]

    ratings = user_item_matrix.iloc[similar_users_idx].mean(axis=0)
    top_dest_ids = ratings.sort_values(ascending=False).head(5).index

    recommendations = destinations_df[
        destinations_df['DestinationID'].isin(top_dest_ids)
    ][['Name', 'State', 'Type', 'BestTimeToVisit', 'Popularity']]

    return recommendations

# --------------------------------
# ML Prediction Function
# --------------------------------
def predict_popularity(user_input):
    encoded_input = {}

    for feature in features:
        if feature in label_encoders:
            encoded_input[feature] = label_encoders[feature].transform(
                [user_input[feature]]
            )[0]
        else:
            encoded_input[feature] = user_input[feature]

    input_df = pd.DataFrame([encoded_input])
    prediction = model.predict(input_df)[0]
    return prediction

# -----------------------------
# Routes
# -----------------------------
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/recommendation', methods=['GET', 'POST'])
def recommend():

    if request.method == 'GET':
        return render_template('recommendation.html')

    # -----------------------------
    # Read form data safely
    # -----------------------------
    user_id = request.form.get('user_id')
    name = request.form.get('name')
    type_ = request.form.get('type')
    state = request.form.get('state')
    best_time = request.form.get('best_time')
    preferences = request.form.get('preferences')
    gender = request.form.get('gender')

    adults = int(request.form.get('adults') or 0)
    children = int(request.form.get('children') or 0)

    # -----------------------------
    # Build user input dictionary
    # (MUST match model feature names)
    # -----------------------------
    user_input = {
        'Name_x': name,
        'State': state,
        'Type': type_,
        'BestTimeToVisit': best_time,
        'Preferences': preferences,
        'Gender': gender,
        'NumberOfAdults': adults,
        'NumberOfChildren': children
    }

    # -----------------------------
    # Validation (VERY IMPORTANT)
    # -----------------------------
    for k, v in user_input.items():
        if v is None or v == '':
            return render_template(
                'recommendation.html',
                error=f"Missing value for {k}. Please fill all fields."
            )

    # -----------------------------
    # ML + Collaborative Prediction
    # -----------------------------
    predicted_popularity = predict_popularity(user_input)
    recommended_destinations = collaborative_recommend(user_id)

    return render_template(
        'recommendation.html',
        predicted_popularity=predicted_popularity,
        recommended_destinations=recommended_destinations
    )

# -----------------------------
# Run App
# -----------------------------
if __name__ == '__main__':
    app.run(debug=True)

