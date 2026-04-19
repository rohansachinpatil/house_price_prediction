from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
import joblib
import pandas as pd
import uvicorn
import os

app = FastAPI(title="House Price Prediction API")

# Setup templates directory
templates = Jinja2Templates(directory="templates")

# Load model gracefully
model_path = "models/house_price_model.joblib"
model = None

def get_model():
    global model
    if model is None and os.path.exists(model_path):
        model = joblib.load(model_path)
    return model

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    """Render the homepage with the form."""
    return templates.TemplateResponse(request=request, name="index.html", context={"prediction": None})

@app.post("/predict", response_class=HTMLResponse)
async def predict(
    request: Request,
    GrLivArea: float = Form(...),
    TotalBsmtSF: float = Form(...),
    GarageArea: float = Form(...),
    YearBuilt: int = Form(...),
    OverallQual: int = Form(...),
    LotFrontage: float = Form(0.0),
    Neighborhood: str = Form(...),
    HouseStyle: str = Form(...),
    ExterQual: str = Form(...)
):
    """Handle form submission and return the predicted price."""
    # Build a DataFrame for the prediction
    input_data = pd.DataFrame([{
        "GrLivArea": GrLivArea,
        "TotalBsmtSF": TotalBsmtSF,
        "GarageArea": GarageArea,
        "YearBuilt": YearBuilt,
        "OverallQual": OverallQual,
        "LotFrontage": LotFrontage,  # Defaults to 0 or filled correctly
        "Neighborhood": Neighborhood,
        "HouseStyle": HouseStyle,
        "ExterQual": ExterQual
    }])
    
    current_model = get_model()
    
    if current_model:
        # Predict using the loaded model
        try:
            # We must map empty LotFrontage or specific zero to np.nan so the imputer can handle it
            if LotFrontage == 0.0:
                input_data.loc[0, "LotFrontage"] = float('nan')
                
            prediction = current_model.predict(input_data)[0]
            prediction_text = f"${prediction:,.2f}"
        except Exception as e:
            prediction_text = f"Error during prediction: {str(e)}"
    else:
        prediction_text = "Model not found. Please train the model first by running `python train_pipeline.py`."

    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "prediction": prediction_text,
            "inputs": input_data.to_dict(orient="records")[0]
        }
    )

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=True)
