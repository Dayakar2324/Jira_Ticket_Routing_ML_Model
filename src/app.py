from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel
import joblib
import numpy as np
import os
import json
from datetime import datetime, timezone


model = joblib.load('models/ticket_router_v1.joblib')

app = FastAPI()



# @app.get('/health')
# def health():
#     return {'status':"successfully loaded",
#             'classes': list(model.classes_)}

class Ticket(BaseModel):
    issuekey : str
    summary  : str
    description: str = ""

THRESHOLD = 0.7
LOG_PATH = "predictions.jsonl"
API_KEY = os.getenv("ROUTER_API_KEY")
if not API_KEY:
    raise RuntimeError("Set the ROUTER_API_KEY environment variable before starting the service.")
TEAM_LABELS = {
    "Application":   "ml-application",
    "Backend_Infra": "ml-backend-infra",
    "Not Ours":      "ml-not-ours",
}

@app.post('/predict')
def predict(ticket: Ticket, x_api_key: str = Header(default=None)):
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API key")

    text = ticket.summary + " " + ticket.description
    probability = model.predict_proba([text])[0]
    best_ones_position = np.argmax(probability)
    team = model.classes_[best_ones_position]
    confidence = float(probability[best_ones_position])

    if confidence >= THRESHOLD:
        decision = 'auto'
        labels = TEAM_LABELS[team]
    else:
        decision = 'needs_review'
        labels = 'ml-needs-review'

    result = {
        "issuekey": ticket.issuekey,
        "predicted_team": str(team),
        "confidence": round(confidence, 3),
        "decision": decision,
        "labels": labels,
    }

    record = dict(result)
    record["timestamp"] = datetime.now(timezone.utc).isoformat()
    with open(LOG_PATH, "a") as f:
        f.write(json.dumps(record) + "\n")

    return result





