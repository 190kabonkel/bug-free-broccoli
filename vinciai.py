from flask import Flask, render_template_string, request
import joblib
import os
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

app = Flask(__name__)

# --- Configuration ---
MODEL_FILE = "vinci_gpt_model.pkl"
VECTORIZER_FILE = "vinci_gpt_vectorizer.pkl"
TRAINING_FILE = "training_data.txt"

# Global variables to store model data
model = None
vectorizer = None

# --- 1. Load Training Data ---
def load_training_data():
    questions = []
    answers = []
    if os.path.exists(TRAINING_FILE):
        with open(TRAINING_FILE, "r", encoding="utf-8") as f:
            for line in f:
                if "|" in line:
                    q, a = line.strip().split("|", 1)
                    questions.append(q)
                    answers.append(a)
    return questions, answers

# --- 2. Train and Save ---
def train_and_save(questions, answers):
    vectorizer = CountVectorizer()
    X = vectorizer.fit_transform(questions)
    model = MultinomialNB()
    model.fit(X, answers)
    
    joblib.dump(model, MODEL_FILE)
    joblib.dump(vectorizer, VECTORIZER_FILE)
    return model, vectorizer

# --- 3. Check/Load Model (Smart Caching) ---
def load_or_train_model():
    global model, vectorizer
    
    # Fast path: Check if files exist and training data is older
    if os.path.exists(MODEL_FILE) and os.path.exists(VECTORIZER_FILE):
        if os.path.exists(TRAINING_FILE):
            if os.path.getmtime(TRAINING_FILE) <= os.path.getmtime(MODEL_FILE):
                try:
                    model = joblib.load(MODEL_FILE)
                    vectorizer = joblib.load(VECTORIZER_FILE)
                    return "✅ Model loaded from disk."
                except:
                    pass # Fall through to retrain if corrupt

    if not os.path.exists(TRAINING_FILE):
        return "❌ Error: No training_data.txt found."

    questions, answers = load_training_data()
    if not questions:
        return "❌ Error: Training file is empty."

    model, vectorizer = train_and_save(questions, answers)
    return f"✅ Trained on {len(questions)} pairs."

# --- 4. Prediction Logic ---
def ask_vinci(user_input):
    if model is None:
        return "Error: Model not ready. Please check training data."
    
    X = vectorizer.transform([user_input])
    prediction = model.predict(X)
    probs = model.predict_proba(X)
    confidence = float(np.max(probs))
    
    # Simple fallback if confidence is weird (though <0 is impossible for NB)
    if confidence < 0.001: 
        return "No matches found. Try rephrasing."
    
    return prediction

# --- 5. Initialize Model on Startup ---
try:
    print(load_or_train_model())
except Exception as e:
    print(f"Error initializing: {e}")

# --- 6. Web Pages ---

# Simple HTML Template (Single file for simplicity)
HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>VinciGPT</title>
    <style>
        body { font-family: Arial, sans-serif; max-width: 600px; margin: 50px auto; padding: 20px; background: #f4f4f9; }
        .container { background: white; padding: 20px; border-radius: 10px; box-shadow: 0 4px 6px rgba(0,0,0,0.1); }
        h1 { color: #333; text-align: center; }
        textarea { width: 100%; height: 100px; padding: 10px; border: 1px solid #ddd; border-radius: 5px; resize: vertical; margin-bottom: 10px; }
        button { background: #007bff; color: white; border: none; padding: 10px 20px; border-radius: 5px; cursor: pointer; font-size: 16px; width: 100%; }
        button:hover { background: #0056b3; }
        .result { margin-top: 20px; padding: 15px; background: #e9ecef; border-radius: 5px; border-left: 5px solid #007bff; }
        .status { text-align: center; color: #666; font-size: 14px; margin-bottom: 20px; }
    </style>
</head>
<body>
    <div class="container">
        <h1>VinciGPT</h1>
        <p class="status">{{ status }}</p>
        
        <form method="POST">
            <textarea name="question" placeholder="Ask Vinci something..." required></textarea>
            <button type="submit">Ask Vinci</button>
        </form>

        {% if response %}
        <div class="result">
            <strong>VinciGPT:</strong> {{ response }}
        </div>
        {% endif %}
    </div>
</body>
</html>
"""

@app.route('/', methods=['GET', 'POST'])
def home():
    status = "Loading..." if model is None else "Ready"
    response = None
    
    if request.method == 'POST':
        question = request.form.get('question', '').strip()
        if question:
            response = ask_vinci(question)
    
    return render_template_string(HTML_TEMPLATE, status=status, response=response)

if __name__ == '__main__':
    # This tells PythonAnywhere to run the app
    app.run()