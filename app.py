#import the necessary libraries
from flask import Flask,request, render_template
import numpy as np
import pickle

#initialize the flask application
app = Flask(__name__)

#load the model
with open("iris_model.pkl", "rb") as file:
    model = pickle.load(file)

#define the home route - this is the url that users will visit to access the web app
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # get input features
    sepal_length = float(request.form['sepal_length'])
    sepal_width = float(request.form['sepal_width'])
    petal_length = float(request.form['petal_length'])
    petal_width = float(request.form['petal_width'])

    # create feature array
    features = np.array([[sepal_length, sepal_width, petal_length, petal_width]])

    # make prediction
    prediction = model.predict(features)

    # since your model already returns the string label, just use it directly
    predicted_species = prediction[0]  # e.g., 'Iris-virginica'

    return render_template('index.html', prediction=f"Predicted species: {predicted_species}")




if __name__ == '__main__':
    app.run(debug=True)









