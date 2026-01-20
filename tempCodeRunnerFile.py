from flask import Flask, render_template,request
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import pickle
import numpy as np

# app
app = Flask(__name__)

# Load datasets and models
features = ['Name_x', 'State', 'Type', 'BestTimeToVisit', 'Preferences', 'Gender', 'NumberOfAdults', 'NumberOfChildren']
model = pickle.load(open('model.pkl','rb'))

label_encoders = pickle.load(open('label_encoders.pkl','rb'))



destinations_df= pd.read_csv('Expanded_Destinations.csv')

destinations_df = pd.read_csv('Expanded_Destinations.csv')



df = pd.read_csv('final_df.csv')

userhistory_df = pd.read_csv('Final_Updated_Expanded_UserHistory.csv')


# Collaborative Filtering Function
# Create a user-item matrix based on user history
user_item_matrix = userhistory_df.pivot(index='UserID', columns='DestinationID', values='ExperienceRating')

# Fill missing values with 0 (indicating no rating/experience)
user_item_matrix.fillna(0, inplace=True)

# Compute cosine similarity between users
user_similarity = cosine_similarity(user_item_matrix)


# Function to recommend destinations based on user similarity
def collaborative_recommend(user_id, user_similarity, user_item_matrix, destinations_df):
    """
    Recommends destinations based on collaborative filtering.

    Args:
    - user_id: ID of the user for whom recommendations are to be made.
    - user_similarity: Cosine similarity matrix for users.
    - user_item_matrix: User-item interaction matrix (e.g., ratings or preferences).
    - destinations_df: DataFrame containing destination details.

    Returns:
    - DataFrame with recommended destinations and their details.
    """
    # Find similar users
    similar_users = user_similarity[user_id - 1]

    # Get the top 5 most similar users
    similar_users_idx = np.argsort(similar_users)[::-1][1:6]

    # Get the destinations liked by similar users
    similar_user_ratings = user_item_matrix.iloc[similar_users_idx].mean(axis=0)

    # Recommend the top 5 destinations
    recommended_destinations_ids = similar_user_ratings.sort_values(ascending=False).head(5).index

    # Filter the destinations DataFrame to include detailed information
    recommendations = destinations_df[destinations_df['DestinationID'].isin(recommended_destinations_ids)][[
        'DestinationID', 'Name', 'State', 'Type', 'Popularity', 'BestTimeToVisit'
    ]]

    return recommendations

# Prediction system
def recommend_destinations(user_input, model, label_encoders, features, data):
    # Encode user input
    encoded_input = {}
    for feature in features:
        if feature in label_encoders:
            encoded_input[feature] = label_encoders[feature].transform([user_input[feature]])[0]
        else:
            encoded_input[feature] = user_input[feature]

    # Convert to DataFrame
    input_df = pd.DataFrame([encoded_input])

    # Predict popularity
    predicted_popularity = model.predict(input_df)[0]

    return predicted_popularity


# Route for the Home Page
@app.route('/')
def index():
    return render_template('index.html')
# Route for Travel Recommendation Page
@app.route('/recommendation')
def recommendation():
    return render_template('recommendation.html')

# Route for the recommendation
@app.route('/recommendation', methods=['GET', 'POST'])
def recommend():

    if request.method == 'GET':
        return render_template('recommendation.html')

    # 🔽 PUT YOUR CODE HERE (THIS ANSWERS YOUR QUESTION)
    user_id = request.form.get('user_id')
    name = request.form.get('name')
    type_ = request.form.get('type')
    state = request.form.get('state')
    best_time = request.form.get('best_time')
    preferences = request.form.get('preferences')
    gender = request.form.get('gender')
    adults = request.form.get('adults')
    children = request.form.get('children')

    # continue with ML logic below
    # prediction = model.predict(...)
    return render_template(
        'recommendation.html',
        predicted_popularity=predicted_popularity,
        recommended_destinations=recommended_destinations
    )

        # Prediction function for popularity (if applicable)
        predicted_popularity = recommend_destinations(user_input, model, label_encoders, features, df)

        # Render the recommendation page with recommendations
        return render_template('recommendation.html', recommended_destinations=recommended_destinations,
                               predicted_popularity=predicted_popularity)
    return render_template('recommendation.html')


if __name__ == '__main__':
    # Run the app in debug mode
    app.run(debug=True)
