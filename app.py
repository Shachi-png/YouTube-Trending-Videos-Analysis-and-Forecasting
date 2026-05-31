
from flask import Flask, request, jsonify
import pickle
import numpy as np

app = Flask(__name__)

with open('youtube_model.pkl', 'rb') as file:
    model = pickle.load(file)

@app.route('/')
def home():
    return "YouTube Views Prediction API Running"

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json

    likes = data['likes']
    dislikes = data['dislikes']
    comment_count = data['comment_count']

    features = np.array([[likes, dislikes, comment_count]])

    prediction = model.predict(features)

    return jsonify({
        'predicted_views': float(prediction[0])
    })

if __name__ == '__main__':
    app.run()
