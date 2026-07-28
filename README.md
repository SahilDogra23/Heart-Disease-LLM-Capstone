# Heart Disease Risk Assistant: an LLM Interface over a Trained ML Model

A natural-language application that estimates heart disease risk. A user describes their health in plain English, an LLM extracts the clinical features, a trained scikit-learn model produces the risk probability, and the LLM explains the result conversationally.

## What it does and who it is for

Most ML models are locked behind a form: thirteen numeric fields a non-expert cannot easily fill in. This project puts a natural-language layer in front of a heart disease risk model so anyone can just describe themselves ("I'm a 55-year-old man with chest pain and cholesterol around 240") and get a clear, explained estimate. It is aimed at non-technical users who want an approachable first-pass risk indication, with explicit reminders that it is not medical advice.

The key design principle: the trained model makes the prediction, the LLM is only the interface. The LLM translates language into structured features on the way in and translates the model's output into plain English on the way out. It never estimates risk itself, which is what keeps the prediction grounded in real data rather than model hallucination.

## Architecture

The system is a pipeline of small, single-purpose modules:

```
User sentence
    -> parser.py        extract 13 features from natural language (LLM, JSON mode)
    -> interface.py     decide: predict, ask for more, or decline (edge-case logic)
    -> predictor.py     run the real trained model, return label + probability
    -> responder.py     turn the result into a warm, plain-English reply (LLM)
    -> app.py           Streamlit chat UI
```

Two LLM calls bracket the deterministic core. Input parsing uses temperature 0 for reliable extraction and marks any unmentioned feature as null rather than guessing. Response generation uses a little temperature so replies read naturally. Between them sits ordinary Python: the model prediction and the edge-case decision logic, both fully testable without the LLM.

Edge cases are handled explicitly. Features a user can report (age, sex, chest pain, blood pressure, cholesterol, max heart rate, exercise angina, ST depression) are required; if any are missing the system asks rather than guesses. Clinical-test features (fasting blood sugar, resting ECG, ST slope, vessel count, thalassemia) are filled with population defaults and the assumption is disclosed. Input with no recognizable features is politely declined as out of scope.

## Results

Five model configurations were compared with MLflow across logistic regression, random forest, and SVM. Logistic regression was selected as the best model, optimizing for recall since a missed positive (a sick patient told they are fine) is the costliest error in a medical screen.

| Metric | Score |
|---|---|
| Recall | ~0.85 |
| Accuracy | ~0.84 |
| Precision | ~0.85 |
| F1 | ~0.85 |

An interesting finding: the simplest model beat the more complex ones. Logistic regression outperformed random forest and SVM, which is common on small, mostly linear tabular datasets and a reminder that complexity is not free.

## Tech stack

- Modeling: scikit-learn, pandas
- Experiment tracking: MLflow
- LLM: Groq (Llama 3.3 70B) via the OpenAI-compatible API
- Interface: Streamlit
- Testing: pytest

Because the LLM is accessed through the OpenAI-compatible standard, switching providers (Groq, Nebius, OpenAI) is a two-line change to the base URL and model name.

## Project structure

```
.
|-- README.md
|-- requirements.txt
|-- .env.example            # template for the API key (real .env is gitignored)
|-- configs/
|   `-- config.yaml         # training hyperparameters and settings
|-- src/
|   |-- data_preprocessing.py
|   |-- train.py            # training with MLflow logging
|   |-- evaluate.py
|   |-- build_model.py      # fits and saves the production model
|   |-- parser.py           # natural language -> features
|   |-- predictor.py        # loads model, returns prediction + probability
|   |-- interface.py        # edge-case decision logic
|   |-- responder.py        # result -> plain-English reply
|   `-- app.py              # Streamlit chat interface
|-- tests/
|   |-- test_preprocessing.py
|   |-- test_model.py
|   |-- test_interface.py
|   `-- sample_heart.csv
|-- compare_experiments.py  # queries MLflow for the best run
`-- data/                   # heart.csv lives here, not committed to Git
```

## Setup

```bash
git clone https://github.com/SahilDogra23/Heart-Disease-LLM-Capstone.git
cd Heart-Disease-LLM-Capstone
pip install -r requirements.txt
```

### API key

Copy the template and add your Groq key:

```bash
cp .env.example .env
```

Then edit `.env` and set `GROQ_API_KEY` to a key from console.groq.com (free tier, no card). The real `.env` is gitignored and never committed.

### Data and model

The dataset is not committed to Git. Download `heart.csv` from the
[Kaggle Heart Disease dataset](https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset)
and place it at `data/heart.csv`. Then build the trained model file:

```bash
python -m src.build_model
```

This fits the model and saves it to `models/model.pkl`, which the app loads.

## Usage

Run the chat app:

```bash
streamlit run src/app.py
```

Then describe your health details in the chat box. Examples:

- Full: "I'm a 58-year-old man with asymptomatic chest pain, blood pressure 140, cholesterol 260, max heart rate 140, exercise angina, oldpeak 2."
- Partial: "I'm a 50-year-old woman." (the app asks for more)
- Off-topic: "Tell me a joke." (the app declines)

Other commands:

```bash
python -m src.train --config configs/config.yaml   # train and log to MLflow
python compare_experiments.py                       # find the best run
python -m pytest tests/ -v                           # run the test suite
```

## Reflection

What I learned: the most valuable idea in this project was the separation between the model and the LLM. Treating the LLM strictly as a translation layer, never as the predictor, kept the system honest and made every part independently testable. I also learned to test a system with a nondeterministic external API by isolating the deterministic decision logic and only making one live call to prove the integration.

What was challenging: input parsing was the hardest part. Getting the LLM to reliably return structured JSON, respect the feature encodings, and mark missing values as null rather than inventing them took careful prompt design and JSON mode. Handling incomplete input gracefully, deciding when to predict versus ask, was as much a design decision as a coding one.

What I would improve with more time: I would add per-feature explanations of how much each factor contributed to the prediction (for example with SHAP values), so the response could say which inputs drove the risk rather than describing them generally. I would also containerize the app with Docker for one-command setup, and add a small confidence indicator that reflects how many features were assumed rather than provided.
