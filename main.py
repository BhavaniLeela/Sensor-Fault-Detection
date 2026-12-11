
import os
import pandas as pd

from sensor.logger import logging
from sensor.pipeline.training_pipeline import TrainPipeline
from sensor.utils.main_utils import read_yaml_file, load_object
from sensor.constant.training_pipeline import SAVED_MODEL_DIR
from sensor.constant.application import APP_HOST, APP_PORT
from sensor.ml.model.estimator import ModelResolver, TargetValueMapping

from fastapi import FastAPI, File, UploadFile
from fastapi.responses import Response, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from starlette.responses import RedirectResponse
from uvicorn import run as app_run


# Environment configuration
env_file_path = os.path.join(os.getcwd(), "env.yaml")


def set_env_variable(env_file_path):

    if os.getenv("MONGO_DB_URL") is None:

        env_config = read_yaml_file(env_file_path)

        os.environ["MONGO_DB_URL"] = env_config["MONGO_DB_URL"]


# Initialize FastAPI application
app = FastAPI(
    title="Sensor Fault Detection",
    description="Machine Learning API for APS Fault Detection",
    version="1.0.0"
)


# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)


# Home endpoint
@app.get("/", tags=["Home"])
async def index():

    return RedirectResponse(url="/docs")


# Model training endpoint
@app.get("/train", tags=["Training"])
def train_route():

    try:

        train_pipeline = TrainPipeline()

        if train_pipeline.is_pipeline_running:

            return Response(
                content="Training pipeline is already running.",
                status_code=409,
                media_type="text/plain"
            )

        message = train_pipeline.run_pipeline()

        return Response(
            content=message,
            status_code=200,
            media_type="text/plain"
        )

    except Exception as e:

        logging.exception(e)

        return Response(
            content=f"Error Occurred! {e}",
            status_code=500,
            media_type="text/plain"
        )


# Prediction endpoint
@app.post(
    "/predict",
    tags=["Prediction"],
    response_class=HTMLResponse
)
def predict_route(file: UploadFile = File(...)):

    try:

        # Validate uploaded file
        if not file.filename or not file.filename.lower().endswith(".csv"):

            return Response(
                content="Please upload a valid CSV file.",
                status_code=400,
                media_type="text/plain"
            )

        # Read uploaded CSV
        df = pd.read_csv(file.file)

        if df.empty:

            return Response(
                content="Uploaded CSV file is empty.",
                status_code=400,
                media_type="text/plain"
            )

        # Initialize model resolver
        model_resolver = ModelResolver(
            model_dir=SAVED_MODEL_DIR
        )

        # Check model availability
        if not model_resolver.is_model_exists():

            return Response(
                content="Model is not available. Please train the model first.",
                status_code=404,
                media_type="text/plain"
            )

        # Load latest saved model
        best_model_path = model_resolver.get_best_model_path()

        model = load_object(file_path=best_model_path)

        # Generate predictions
        y_pred = model.predict(df)

        # Add predictions to dataframe
        df["predicted_column"] = y_pred

        # Convert numerical labels into neg and pos
        df["predicted_column"] = df["predicted_column"].replace(
            TargetValueMapping().reverse_mapping()
        )

        # Validate predicted labels
        if not df["predicted_column"].isin(["neg", "pos"]).all():

            raise ValueError("Unexpected prediction labels received.")

        # Create simplified prediction results
        result = pd.DataFrame({

            "Record": range(1, len(df) + 1),

            "Prediction": df["predicted_column"],

            "Status": df["predicted_column"].map({
                "neg": "No APS-related fault predicted",
                "pos": "APS-related fault predicted"
            })

        })

        # Calculate prediction summary
        total_records = len(result)

        positive_count = int(
            (result["Prediction"] == "pos").sum()
        )

        negative_count = int(
            (result["Prediction"] == "neg").sum()
        )

        logging.info(
            f"Prediction completed: "
            f"Total={total_records}, "
            f"Positive={positive_count}, "
            f"Negative={negative_count}"
        )

        # Generate HTML response
        html_content = f"""
        <!DOCTYPE html>
        <html>

        <head>

            <title>Sensor Fault Detection Results</title>

            <style>

                body {{
                    font-family: Arial, sans-serif;
                    background-color: #f4f6f9;
                    padding: 30px;
                    color: #1e293b;
                }}

                h1 {{
                    color: #1e293b;
                    text-align: center;
                }}

                .summary {{
                    display: flex;
                    flex-wrap: wrap;
                    justify-content: center;
                    gap: 20px;
                    margin: 30px 0;
                }}

                .card {{
                    background: white;
                    padding: 20px;
                    border-radius: 10px;
                    min-width: 180px;
                    text-align: center;
                    box-shadow: 0 2px 8px #00000015;
                }}

                .total {{
                    color: #2563eb;
                }}

                .positive {{
                    color: #dc2626;
                }}

                .negative {{
                    color: #16a34a;
                }}

                table {{
                    border-collapse: collapse;
                    width: 100%;
                    background: white;
                }}

                th {{
                    background-color: #1e293b;
                    color: white;
                    padding: 14px;
                    text-align: center;
                }}

                td {{
                    padding: 12px;
                    text-align: center;
                    border: 1px solid #e2e8f0;
                }}

                tr:nth-child(even) {{
                    background-color: #f8fafc;
                }}

                tr:hover {{
                    background-color: #e2e8f0;
                }}

                .note {{
                    margin-top: 20px;
                    color: #64748b;
                    text-align: center;
                }}

            </style>

        </head>

        <body>

            <h1>Sensor Fault Detection Results</h1>

            <div class="summary">

                <div class="card">
                    <h3>Total Records</h3>
                    <h2 class="total">{total_records}</h2>
                </div>

                <div class="card">
                    <h3>Faults Predicted</h3>
                    <h2 class="positive">{positive_count}</h2>
                </div>

                <div class="card">
                    <h3>No APS Fault Predicted</h3>
                    <h2 class="negative">{negative_count}</h2>
                </div>

            </div>

            {result.to_html(index=False, border=0)}

            <p class="note">
                These results are machine learning predictions,
                not confirmed mechanical diagnoses.
            </p>

        </body>

        </html>
        """

        return HTMLResponse(
            content=html_content,
            status_code=200
        )

    except pd.errors.EmptyDataError:

        return Response(
            content="Uploaded CSV file is empty.",
            status_code=400,
            media_type="text/plain"
        )

    except Exception as e:

        logging.exception(e)

        return Response(
            content=f"Error Occurred! {e}",
            status_code=500,
            media_type="text/plain"
        )


# Start application
if __name__ == "__main__":

    set_env_variable(env_file_path)

    app_run(
        app,
        host=APP_HOST,
        port=APP_PORT
    )
