# VinciGPT — modern GUI (CustomTkinter)
# Install first:  pip install customtkinter
# Run:            python vinciai_gui.py   (naast training_data.txt)
import os
try:
    import customtkinter as ctk
except ImportError:
    raise SystemExit("CustomTkinter ontbreekt. Run: pip install customtkinter")

import joblib
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# ---------- Model (ongewijzigd) ----------
MODEL_FILE = "vinci_gpt_model.pkl"
VECTORIZER_FILE = "vinci_gpt_vectorizer.pkl"
TRAINING_FILE = "training_data.txt"
model = None
vectorizer = None

def load_training_data():
    q, a = [], []
    if os.path.exists(TRAINING_FILE):
        with open(TRAINING_FILE, "r", encoding="utf-8") as f:
            for line in f:
                if "|" in line:
                    x, y = line.strip().split("|", 1)
                    q.append(x); a.append(y)
    return q, a

def train_and_save(q, a):
    vec = CountVectorizer(); X = vec.fit_transform(q)
    m = MultinomialNB(); m.fit(X, a)
    joblib.dump(m, MODEL_FILE); joblib.dump(vec, VECTORIZER_FILE)
    return m, vec

def load_or_train_model():
    global model, vectorizer
    if os.path.exists(MODEL_FILE) and os.path.exists(VECTORIZER_FILE):
        if os.path.exists(TRAINING_FILE) and os.path.getmtime(TRAINING_FILE) <= os.path.getmtime(MODEL_FILE):
            try:
                model = joblib.load(MODEL_FILE); vectorizer = joblib.load(VECTORIZER_FILE)
                return "Model loaded"
            except Exception:
                pass
    if not os.path.exists(TRAINING_FILE): return "training_data.txt not found"
    q, a = load_training_data()
    if not q: return "Training file is empty"
    model, vectorizer = train_and_save(q, a)
    return f"Trained on {len(q)} pairs"

def ask_vinci(text):
    if model is None: return "Model not ready."
    X = vectorizer.transform([text])
    pred = model.predict(X)[0]
    if float(np.max(model.predict_proba(X))) < 0.001:
        return "No match found. Try rephrasing it."
    return pred

# ---------- Theme ----------
ctk.set_appearance_mode("light")
ctk.set_default_color_theme("blue")
BG = "#FFFFFF"
CHAT_BG = "#F9F9FB"
USER_BG = "#0F0F0F"
USER_FG = "#FFFFFF"
BOT_BG = "#FFFFFF"
BOT_BORDER = "#E9E9EC"
MUTED = "#8A8A93"
TEXT = "#17171A"
ACCENT = "#0F0F0F"

SUGGESTIONS = ["Tell me a joke", "What does VinciDebt do?", "What is 2+2?", "Who is your best friend?"]

class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("VinciGPT")
        self.geometry("780x720")
        self.minsize(560, 540)
        self.configure(fg_color=BG)

        # --- Header ---
        header = ctk.CTkFrame(self, fg_color=BG, corner_radius=0)
        header.pack(fill="x", padx=20, pady=(14, 0))
        # avatar
        avatar = ctk.CTkFrame(header, width=44, height=44, corner_radius=22, fg_color=ACCENT)
        avatar.pack(side="left")
        avatar.pack_propagate(False)
        ctk.CTkLabel(avatar, text="V", font=("Segoe UI", 17, "bold"), text_color="white").place(relx=0.5, rely=0.5, anchor="center")
        titles = ctk.CTkFrame(header, fg_color="transparent")
        titles.pack(side="left", padx=(12, 0))
        ctk.CTkLabel(titles, text="VinciGPT", font=("Segoe UI", 17, "bold"), text_color=TEXT, anchor="w").pack(anchor="w")
        # status row: green dot + text
        status_row = ctk.CTkFrame(titles, fg_color="transparent")
        status_row.pack(anchor="w")
        self.dot = ctk.CTkFrame(status_row, width=8, height=8, corner_radius=4, fg_color="#FFB020")
        self.dot.pack(side="left", pady=2)
        self.status = ctk.CTkLabel(status_row, text="Loading model…", font=("Segoe UI", 11), text_color=MUTED)
        self.status.pack(side="left", padx=(6, 0))
        # clear
        ctk.CTkButton(header, text="New chat", command=self.clear_chat, width=92, height=32,
                      corner_radius=16, fg_color="#F1F1F3", hover_color="#E8E8EB",
                      text_color=TEXT, font=("Segoe UI", 12)).pack(side="right")

        # --- Chat ---
        self.chat = ctk.CTkScrollableFrame(self, fg_color=CHAT_BG, corner_radius=20, scrollbar_button_color="#D9D9DE", scrollbar_button_hover_color="#C2C2C9")
        self.chat.pack(fill="both", expand=True, padx=20, pady=(12, 8))
        # welcome / empty state (inside scroll area, centered)
        self.welcome = ctk.CTkFrame(self.chat, fg_color="transparent")
        self.welcome.pack(fill="x", pady=(70, 0))
        ctk.CTkLabel(self.welcome, text="What can I do for you?", font=("Segoe UI", 24, "bold"), text_color=TEXT).pack()
        ctk.CTkLabel(self.welcome, text="Ask VinciGPT anything — it answers from its training data.",
                     font=("Segoe UI", 12), text_color=MUTED).pack(pady=(6, 18))
        chips = ctk.CTkFrame(self.welcome, fg_color="transparent")
        chips.pack()
        for s in SUGGESTIONS:
            ctk.CTkButton(chips, text=s, command=lambda t=s: self.send_text(t),
                          corner_radius=18, fg_color="white", border_width=1, border_color=BOT_BORDER,
                          hover_color="#F1F1F3", text_color=TEXT, font=("Segoe UI", 12),
                          height=32).pack(side="left", padx=4)

        # --- Composer (pill) ---
        composer = ctk.CTkFrame(self, fg_color="white", corner_radius=28, border_width=1, border_color=BOT_BORDER)
        composer.pack(fill="x", padx=20, pady=(0, 6))
        self.entry = ctk.CTkEntry(composer, placeholder_text="Message VinciGPT…", font=("Segoe UI", 14),
                                  fg_color="transparent", border_width=0, height=48)
        self.entry.pack(side="left", fill="x", expand=True, padx=(18, 4), pady=6)
        self.entry.bind("<Return>", lambda e: self.ask())
        self.send_btn = ctk.CTkButton(composer, text="↑", command=self.ask, width=40, height=40,
                                       corner_radius=20, fg_color=ACCENT, hover_color="#333333",
                                       text_color="white", font=("Segoe UI", 18, "bold"))
        self.send_btn.pack(side="right", padx=(4, 8), pady=8)
        ctk.CTkLabel(self, text="Enter to send  •  VinciGPT can make mistakes", font=("Segoe UI", 11), text_color=MUTED).pack(pady=(0, 14))

        self._started = False
        self.after(100, self.init_model)
        self.entry.focus_set()

    def init_model(self):
        try: s = load_or_train_model()
        except Exception as e: s = f"Error: {e}"
        self.status.configure(text=s)
        self.dot.configure(fg_color="#22C55E")

    def bubble(self, text, is_user):
        # row that aligns bubble left/right
        row = ctk.CTkFrame(self.chat, fg_color="transparent")
        row.pack(fill="x", pady=3, padx=8)
        # spacer pushes user bubbles right
        if is_user:
            ctk.CTkFrame(row, fg_color="transparent", width=80).pack(side="left")
            b = ctk.CTkFrame(row, fg_color=USER_BG, corner_radius=18)
            b.pack(side="right", anchor="e")
            ctk.CTkLabel(b, text=text, font=("Segoe UI", 13), text_color=USER_FG,
                         wraplength=460, justify="left", anchor="w").pack(padx=14, pady=10)
        else:
            b = ctk.CTkFrame(row, fg_color=BOT_BG, corner_radius=18, border_width=1, border_color=BOT_BORDER)
            b.pack(side="left", anchor="w")
            ctk.CTkLabel(b, text=text, font=("Segoe UI", 13), text_color=TEXT,
                         wraplength=480, justify="left", anchor="w").pack(padx=14, pady=10)
            ctk.CTkFrame(row, fg_color="transparent", width=80).pack(side="left")
        self.chat._parent_canvas.yview_moveto(1.0)

    def send_text(self, text):
        self.bubble(text, True)
        self.bubble(ask_vinci(text), False)

    def ask(self):
        q = self.entry.get().strip()
        if not q: return
        self.entry.delete(0, "end")
        if not self._started:
            self.welcome.pack_forget()
            self._started = True
        self.send_text(q)

    def clear_chat(self):
        for w in self.chat.winfo_children():
            if w is not self.welcome:
                w.destroy()
        self._started = False
        self.welcome.pack(fill="x", pady=(70, 0))
        self.bubble("New chat started. What do you want to ask?", False)

if __name__ == "__main__":
    App().mainloop()
