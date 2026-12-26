import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, render_template_string, request

app = Flask(__name__)

with open(Path(__file__).parent / "random.pkl", "rb") as f:
    model = pickle.load(f)

# ASSUMES LabelEncoder was used (codes follow alphabetical order).
CATEGORIES = {
    "Gender": ["Female", "Male"],
    "Blood Type": ["A+", "A-", "AB+", "AB-", "B+", "B-", "O+", "O-"],
    "Medical Condition": ["Arthritis", "Asthma", "Cancer", "Diabetes",
                          "Hypertension", "Obesity"],
    "Insurance Provider": ["Aetna", "Blue Cross", "Cigna", "Medicare",
                           "UnitedHealthcare"],
    "Admission Type": ["Elective", "Emergency", "Urgent"],
    "Medication": ["Aspirin", "Ibuprofen", "Lipitor", "Paracetamol",
                   "Penicillin"],
}
NUMBERS = {"Age": (0, 120, 1), "Billing Amount": (0, 100000, "any")}

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Test Result Predictor | Asmita Nagre</title>
<style>
  *{box-sizing:border-box}
  body{margin:0;min-height:100vh;font-family:'Segoe UI',system-ui,sans-serif;color:#102a43;
    background:linear-gradient(120deg,#d9f4f1,#e6ecff,#f3e8ff);background-size:300% 300%;animation:drift 14s ease infinite}
  main{max-width:860px;margin:auto;padding:28px 18px}
  h1{margin:0;font-size:2.2rem} .intro{line-height:1.6}
  .pulse{width:100%;height:56px;fill:none;stroke:#0f766e;stroke-width:3}
  .pulse path{stroke-dasharray:1000;animation:beat 3s linear infinite}
  .card{background:#ffffffd9;border-radius:18px;padding:24px;margin-top:20px;
    box-shadow:0 12px 32px #2b3a6722;animation:rise .7s ease both}
  form{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:14px}
  label{display:flex;flex-direction:column;gap:5px;font-weight:600;font-size:.9rem}
  input,select{font:inherit;padding:11px;border:1px solid #9fb3c8;border-radius:10px;background:#fff;color:#102a43}
  input:focus,select:focus{outline:3px solid #5eead4}
  button{grid-column:1/-1;font:inherit;font-weight:700;padding:14px;border:0;border-radius:10px;cursor:pointer;
    color:#fff;background:#0f766e;transition:transform .2s,box-shadow .2s}
  button:hover{transform:translateY(-3px);box-shadow:0 10px 20px #0f766e55}
  .result{font-size:2rem;font-weight:800;margin:0 0 14px;animation:pop .6s ease both}
  .track{height:12px;border-radius:8px;background:#e2e8f0;margin:5px 0 14px;overflow:hidden}
  .fill{height:100%;background:#0f766e;border-radius:8px;transform-origin:left;animation:grow 1.2s ease both}
  footer{text-align:center;font-size:.85rem;padding:18px}
  @keyframes drift{50%{background-position:100% 50%}}
  @keyframes beat{from{stroke-dashoffset:1000}to{stroke-dashoffset:0}}
  @keyframes rise{from{opacity:0;transform:translateY(24px)}}
  @keyframes pop{from{opacity:0;transform:scale(.6)}}
  @keyframes grow{from{transform:scaleX(0)}}
  @media(prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
</style>
</head>
<body>
<main>
  <h1>Test Result Predictor</h1>
  <p class="intro">A Random Forest model ({{ trees }} trees, {{ features }} features) that classifies a
     patient record as Normal, Abnormal or Inconclusive.</p>
  <svg class="pulse" viewBox="0 0 800 60" preserveAspectRatio="none" aria-hidden="true">
    <path d="M0 30H200l18-18 20 38 22-46 18 26H500l18-18 20 38 22-46 18 26H800"/></svg>

  {% if result %}
  <section class="card" id="result">
    <p class="result">Predicted: {{ result }}</p>
    {% for name, pct in scores %}
    {{ name }}: {{ pct }}%
    <div class="track"><div class="fill" style="width:{{ pct }}%"></div></div>
    {% endfor %}
    <small>Percentages are the trees' vote share, not a medical probability.</small>
  </section>
  {% endif %}

  <section class="card">
    {% if error %}<p role="alert"><b>{{ error }}</b></p>{% endif %}
    <form method="post" action="/#result">
      {% for name, (lo, hi, step) in numbers.items() %}
      <label>{{ name }}
        <input type="number" name="{{ name }}" min="{{ lo }}" max="{{ hi }}" step="{{ step }}"
               value="{{ values.get(name, '') }}" required></label>
      {% endfor %}
      {% for name, options in categories.items() %}
      <label>{{ name }}
        <select name="{{ name }}">
          {% for o in options %}<option {{ 'selected' if values.get(name) == o }}>{{ o }}</option>{% endfor %}
        </select></label>
      {% endfor %}
      <button type="submit">Predict test result</button>
    </form>
  </section>
  <footer>Built by Asmita Balaji Nagre with scikit-learn and Flask.<br>
    Student demo only. Do not use for medical decisions.</footer>
</main>
</body>
</html>"""


def build_features(data):
    row = {}
    for name, (lo, hi, _) in NUMBERS.items():
        try:
            value = float(data[name])
        except (KeyError, ValueError):
            raise ValueError(f"Enter a number for {name}.")
        if not lo <= value <= hi:
            raise ValueError(f"{name} must be between {lo} and {hi}.")
        row[name] = value
    for name, options in CATEGORIES.items():
        if data.get(name) not in options:
            raise ValueError(f"Choose a valid {name}.")
        row[name] = options.index(data[name])
    return pd.DataFrame([row])[list(model.feature_names_in_)]


@app.route("/", methods=["GET", "POST"])
def home():
    result, scores, error = None, [], None
    if request.method == "POST":
        try:
            probs = model.predict_proba(build_features(request.form))[0]
            scores = sorted(((c, round(float(p) * 100, 1)) for c, p in zip(model.classes_, probs)),
                            key=lambda x: x[1], reverse=True)
            result = scores[0][0]
        except ValueError as e:
            error = str(e)
    return render_template_string(PAGE, result=result, scores=scores, error=error,
                                  values=request.form, numbers=NUMBERS,
                                  categories=CATEGORIES, trees=len(model.estimators_),
                                  features=model.n_features_in_)


if __name__ == "__main__":
    app.run()
