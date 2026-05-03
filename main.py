from flask import Flask, render_template, request
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
import re

sentiment_analyzer = pipeline(
    "sentiment-analysis",
    model="blanchefort/rubert-base-cased-sentiment"
)

tokenizer = AutoTokenizer.from_pretrained("sberbank-ai/rugpt3medium_based_on_gpt2")
model = AutoModelForCausalLM.from_pretrained("sberbank-ai/rugpt3medium_based_on_gpt2")

app = Flask(__name__)

def generate_recommendation(mood, genre):
    prompt = f"Посоветуй фильм жанра {genre} для человека с настроением {mood}. Только название."
    inputs = tokenizer(prompt, return_tensors="pt")
    outputs = model.generate(**inputs, max_length=40, do_sample=True, top_p=0.7, temperature=0.7)
    text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return text[len(prompt):].strip()

def extract_film_title(text: str) -> str:
    match = re.search(r"«([^»]{2,100})»", text)
    if match:
        return match.group(1)
    return text.strip().split("\n")[0][:80]

@app.route("/", methods=["GET", "POST"])
def index():
    recommendation = ""
    if request.method == "POST":
        genre = request.form.get("genre", "любого жанра")
        mood = request.form.get("mood", "нейтральное настроение")

        ai_text = generate_recommendation(mood, genre)
        film = extract_film_title(ai_text)
        recommendation = f"Фильм: {film}"

    return render_template("index.html", recommendation=recommendation)

if __name__ == "__main__":
    app.run(debug=True)