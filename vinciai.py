import customtkinter as ctk
import joblib
import numpy as np
import os
import time
import threading
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# --- Configuration ---
MODEL_FILE = "vinci_gpt_model.pkl"
VECTORIZER_FILE = "vinci_gpt_vectorizer.pkl"
TRAINING_FILE = "training_data.txt"

# --- Logic Functions ---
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

def train_and_save(questions, answers):
    vectorizer = CountVectorizer()
    X = vectorizer.fit_transform(questions)
    model = MultinomialNB()
    model.fit(X, answers)
    joblib.dump(model, MODEL_FILE)
    joblib.dump(vectorizer, VECTORIZER_FILE)
    return model, vectorizer

def check_and_update_model():
    # Fast path: skip retraining if training data hasn't changed since last save
    if os.path.exists(MODEL_FILE) and os.path.exists(VECTORIZER_FILE):
        if os.path.exists(TRAINING_FILE):
            model_mtime = os.path.getmtime(MODEL_FILE)
            data_mtime = os.path.getmtime(TRAINING_FILE)
            if data_mtime <= model_mtime:
                try:
                    return joblib.load(MODEL_FILE), joblib.load(VECTORIZER_FILE), "✅ Model loaded."
                except:
                    pass  # Fall through to retrain
        else:
            try:
                return joblib.load(MODEL_FILE), joblib.load(VECTORIZER_FILE), "✅ Model loaded."
            except:
                return None, None, "❌ Error: Corrupt model file."

    if not os.path.exists(TRAINING_FILE):
        return None, None, "❌ Error: No training data found."

    questions, answers = load_training_data()
    if not questions:
        return None, None, "❌ Error: Training file is empty."

    model, vectorizer = train_and_save(questions, answers)
    return model, vectorizer, f"✅ Trained on {len(questions)} pairs."

def ask_vinci(user_input, model, vectorizer):
    if model is None:
        return "Error: Model not ready."
    X = vectorizer.transform([user_input])
    prediction = model.predict(X)
    probs = model.predict_proba(X)
    confidence = float(np.max(probs))
    if confidence < 0.0:
        return "No matches found."
    return prediction[0]

# --- GUI ---
class VinciGPT(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("VinciGPT")
        self.geometry("500x620")
        self.resizable(False, False)
        ctk.set_appearance_mode("Dark")
        ctk.set_default_color_theme("blue")

        self.model = None
        self.vectorizer = None

        # Header
        header = ctk.CTkLabel(self, text="VinciGPT", font=("Arial", 22, "bold"))
        header.pack(pady=(16, 2))

        self.status_text = ctk.CTkLabel(self, text="Loading...", font=("Arial", 11), text_color="gray")
        self.status_text.pack(pady=(0, 8))

        # Chat display
        self.chat_display = ctk.CTkScrollableFrame(self, width=460, height=420, fg_color=("gray95", "gray10"))
        self.chat_display.pack(pady=4, padx=10, fill="both", expand=True)

        # Input area
        self.input_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.input_frame.pack(fill="x", padx=10, pady=10)

        self.entry = ctk.CTkEntry(self.input_frame, placeholder_text="Ask VinciGPT something...", height=40)
        self.entry.pack(side="left", fill="x", expand=True, padx=(0, 10))
        self.entry.bind("<Return>", lambda event: self.send_message())

        self.send_btn = ctk.CTkButton(self.input_frame, text="Send", command=self.send_message, height=40, width=80)
        self.send_btn.pack(side="right")

        # Load model in background immediately
        self.after(50, self.load_model_thread)

    def load_model_thread(self):
        threading.Thread(target=self.load_model, daemon=True).start()

    def load_model(self):
        self.model, self.vectorizer, msg = check_and_update_model()
        self.after(0, lambda: self.status_text.configure(text=msg))
        self.after(0, lambda: self.add_message("VinciGPT", "Hello! I am VinciGPT. Ask me anything! 🤖"))

    def add_message(self, sender, text):
        is_user = sender == "User"
        bubble_color = ("#3B82F6", "#1D4ED8") if is_user else ("gray20", "gray25")
        anchor = "e" if is_user else "w"

        outer = ctk.CTkFrame(self.chat_display, fg_color="transparent")
        outer.pack(fill="x", padx=6, pady=3)

        frame = ctk.CTkFrame(outer, fg_color=bubble_color, corner_radius=12)
        frame.pack(anchor=anchor, padx=4)

        label = ctk.CTkLabel(
            frame,
            text=f"{sender}: {text}",
            text_color="white",
            wraplength=360,
            justify="left",
            font=("Arial", 13)
        )
        label.pack(padx=12, pady=8)

        self.after(50, self.chat_display._parent_canvas.yview_moveto, 1.0)

    def send_message(self):
        user_text = self.entry.get().strip()
        if not user_text:
            return

        self.entry.delete(0, "end")
        self.add_message("User", user_text)

        # Quit commands close the app
        if user_text.lower() in ["quit", "exit", "bye"]:
            self.add_message("VinciGPT", "Goodbye! Remember, become potato. 🥔")
            self.after(1200, self.destroy)
            return

        self.send_btn.configure(state="disabled")
        self.status_text.configure(text="Thinking...")

        def get_response():
            time.sleep(1.5)
            response = ask_vinci(user_text, self.model, self.vectorizer)
            self.after(0, lambda: self.add_message("VinciGPT", response))
            self.after(0, lambda: self.status_text.configure(text="Ready"))
            self.after(0, lambda: self.send_btn.configure(state="normal"))

        threading.Thread(target=get_response, daemon=True).start()

if __name__ == "__main__":
    app = VinciGPT()
    app.mainloop()
