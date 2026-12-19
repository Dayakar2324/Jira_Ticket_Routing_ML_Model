# Train the production ticket-routing model on all labeled data and save it.
import pandas as pd
import joblib
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# 1. Load the three final datasets
train      = pd.read_csv("data/train.csv")
validation = pd.read_csv("data/val.csv")
test       = pd.read_csv("data/test.csv")

# 2. Empty text -> "" (same as in Colab)
for part in [train, validation, test]:
    part["text"] = part["text"].fillna("")

# 3. Combine into one table
all_data = pd.concat([train, validation, test], ignore_index=True)
print("Tickets:", all_data.shape)

# 4. Same model and settings as evaluated in Colab
model = Pipeline([
    ("tfidf", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
    ("clf",   LogisticRegression(class_weight="balanced", max_iter=1000)),
])

# 5. Train on all data
model.fit(all_data["text"], all_data["label"])

# 6. Save the model file
joblib.dump(model, "models/ticket_router_v1.joblib")
print("Saved models/ticket_router_v1.joblib")

# 7. Check: same two examples as in Colab
examples = ["Please whitelist these IPs for API access",
            "Need to add a new fix version to ENG project"]
print(model.classes_)
print(model.predict_proba(examples).round(2))
