import joblib
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from torch import nn

BASE_DIR = Path(__file__).parent


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer_stack = nn.Sequential(
            nn.Linear(12, 20),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(20, 20),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(20, 20),
            nn.ReLU(),
            nn.Linear(20, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer_stack(x)


model = Model()
model.load_state_dict(torch.load(BASE_DIR / "models" / "model.pth", map_location="cpu"))
model.eval()

scaler = joblib.load(BASE_DIR / "models" / "scaler.pkl")

app = FastAPI(title="LoanPredict")
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")


class LoanRequest(BaseModel):
    age: float
    income: float
    loan_amount: float
    credit_score: float
    years_experience: float
    education: int           # 0-4
    employment_type: str     # "employed", "self_employed", "unemployed"
    city: str                # "chicago", "houston", "new_york", "san_francisco"
    gender: str              # "male", "female"


class LoanResponse(BaseModel):
    approved: bool
    label: str
    probability: float


@app.get("/")
def root():
    return FileResponse(BASE_DIR / "static" / "index.html")


@app.post("/predict", response_model=LoanResponse)
def predict(req: LoanRequest):
    emp_self = 1 if req.employment_type == "self_employed" else 0
    emp_unemp = 1 if req.employment_type == "unemployed" else 0

    city_houston = 1 if req.city == "houston" else 0
    city_ny = 1 if req.city == "new_york" else 0
    city_sf = 1 if req.city == "san_francisco" else 0

    gender_male = 1 if req.gender == "male" else 0

    features = np.array([[
        req.age,
        req.income,
        req.loan_amount,
        req.credit_score,
        req.years_experience,
        req.education,
        emp_self,
        emp_unemp,
        city_houston,
        city_ny,
        city_sf,
        gender_male,
    ]], dtype=np.float32)

    features_scaled = scaler.transform(features).astype(np.float32)
    tensor = torch.tensor(features_scaled)

    with torch.inference_mode():
        logit = model(tensor)
        prob = torch.sigmoid(logit).item()

    approved = prob >= 0.5
    return LoanResponse(
        approved=approved,
        label="Loan Approved" if approved else "Not Approved",
        probability=round(prob, 4),
    )
