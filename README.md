# Sensor Fault Detection — End-to-End Machine Learning Pipeline

## Project Overview

Sensor Fault Detection is an end-to-end machine learning application designed to identify Air Pressure System (APS) related failures in heavy-duty commercial vehicles using historical sensor data.

The project integrates data ingestion, data validation, data preprocessing, class imbalance handling, model training, hyperparameter optimization, model evaluation and API-based prediction into a modular machine learning pipeline.

The application uses XGBoost for binary classification, MongoDB for data storage and FastAPI for serving model predictions through a user-friendly HTML dashboard.

## Problem Statement

The Air Pressure System (APS) is an essential component of heavy-duty vehicles that generates compressed air for various operations, including braking and gear changes.

Failures in the APS can affect vehicle performance, increase maintenance costs and create potential safety concerns. Manually identifying the cause of these failures can be time-consuming, especially when dealing with large volumes of sensor data.

This project addresses a binary classification problem in which:

- **Positive Class (pos):** The vehicle failure is related to a specific component of the Air Pressure System.
- **Negative Class (neg):** The vehicle failure is related to components outside the Air Pressure System.

The primary objective is to identify APS-related failures while minimizing incorrect predictions, unnecessary maintenance expenses and missed fault detections.

## Solution Proposed

The proposed solution uses machine learning to analyze numerical sensor readings and classify vehicle failures as APS-related or non-APS-related.

Historical sensor data is retrieved from MongoDB and processed through a structured machine learning pipeline. The pipeline handles duplicate records, missing values, class imbalance and feature validation before training an XGBoost classification model.

The trained model is serialized and integrated with a FastAPI application, allowing users to upload CSV files containing sensor readings and receive classification results.

The prediction dashboard provides:

- Total number of sensor records processed.
- Number of predicted APS-related failures.
- Number of predicted non-APS-related failures.
- Individual record predictions.
- Human-readable prediction status.

This approach demonstrates how machine learning can support predictive maintenance and maintenance-related decision-making.

## Key Features

- End-to-end automated machine learning pipeline.
- MongoDB-based sensor data storage and retrieval.
- Duplicate data identification and removal.
- Reproducible stratified train-test splitting.
- Dataset schema validation.
- Statistical feature distribution analysis.
- Missing-value handling and robust feature scaling.
- Class imbalance handling using SMOTETomek.
- XGBoost-based binary classification.
- Hyperparameter tuning using RandomizedSearchCV.
- Model evaluation and performance logging.
- Automated model persistence and versioning.
- FastAPI-based training and prediction endpoints.
- CSV file-based batch prediction.
- Automatic input feature validation and alignment.
- HTML-based prediction dashboard.
- Docker-based local database infrastructure.

## Tech Stack Used

| Technology | Purpose |
|---|---|
| Python 3.10 | Core programming language for machine learning and application development |
| Pandas | Data cleaning, manipulation and CSV file processing |
| NumPy | Numerical computations and transformed dataset management |
| Scikit-learn | Data preprocessing, train-test splitting, cross-validation and model evaluation |
| XGBoost | Binary classification of APS-related vehicle failures |
| Imbalanced-learn | Handling class imbalance using SMOTETomek |
| SciPy | Statistical feature distribution comparison using the Kolmogorov-Smirnov test |
| MongoDB | Storage and retrieval of historical sensor records |
| PyMongo | Integration between Python and MongoDB |
| FastAPI | Development of model training and prediction REST APIs |
| Uvicorn | ASGI server for running the FastAPI application |
| Docker | Containerized execution of the MongoDB database |
| Dill / Pickle | Serialization and persistence of trained models |
| YAML | Dataset schema and application configuration management |
| HTML & CSS | Prediction dashboard development and styling |
| Swagger UI | Interactive API documentation and endpoint testing |
| Git & GitHub | Source code management and version control |

## Infrastructure Required

### Local Development Infrastructure

- Python 3.10
- Docker Desktop
- MongoDB Docker container
- Python virtual environment
- Git
- Visual Studio Code or any suitable IDE

### Optional Cloud Infrastructure

The original project architecture includes support for cloud-based deployment using:

- AWS S3 — Model and artifact storage.
- AWS EC2 — Application hosting.
- AWS ECR — Docker container image storage.
- GitHub Actions — CI/CD automation.
- Terraform — Infrastructure provisioning.

AWS synchronization has been made optional in the current implementation. An AWS account is not required to execute the application locally.

Cloud deployment is planned as a future enhancement.

## Dataset

The project uses the APS Failure at Scania Trucks dataset, which contains numerical sensor measurements associated with heavy-duty vehicle failures.

**Dataset Source:** [UCI Machine Learning Repository — APS Failure at Scania Trucks](https://archive.ics.uci.edu/dataset/421/aps+failure+at+scania+trucks)

### Dataset Characteristics

The following statistics represent the dataset subset used in the current implementation.

| Description | Value |
|---|---:|
| Initially retrieved records | 72,376 |
| Duplicate records removed | 36,188 |
| Unique sensor records | 36,188 |
| Original input features | 170 |
| Features used for training | 163 |
| Target variable | class |
| Negative class records | 35,188 |
| Positive class records | 1,000 |
| Training records | 28,950 |
| Testing records | 7,238 |

### Target Classification

| Class | Encoded Value | Description |
|---|---:|---|
| neg | 0 | Non-APS-related failure |
| pos | 1 | APS-related failure |

The dataset is highly imbalanced, with approximately 97.24% negative samples and 2.76% positive samples.

SMOTETomek is applied exclusively to the training dataset to address this imbalance while preserving the original testing distribution.

## Project Architecture

The project follows a modular architecture that separates the responsibilities of each machine learning pipeline component.

```text
                    Raw Sensor Dataset
                            |
                            v
                     MongoDB Database
                            |
                            v
                     Data Ingestion
                            |
                            v
              Duplicate Removal and Cleaning
                            |
                            v
                 Stratified Train-Test Split
                            |
                            v
                     Data Validation
                            |
                            v
                   Data Transformation
                            |
                            v
                Training Data Resampling
                       (SMOTETomek)
                            |
                            v
                  XGBoost Model Training
                            |
                            v
                     Model Evaluation
                            |
                            v
                  Model Pusher / Versioning
                            |
                            v
                     Saved Model (.pkl)
                            |
                            v
                       FastAPI API
                            |
                            v
                   Prediction Dashboard
```

## Machine Learning Pipeline

### 1. Data Ingestion

Retrieves historical sensor data from MongoDB and prepares it for further processing.

- Converts MongoDB records into a Pandas DataFrame.
- Removes unnecessary columns according to the dataset schema.
- Identifies and removes duplicate records.
- Performs an 80:20 stratified train-test split.
- Stores training and testing datasets as pipeline artifacts.

### 2. Data Validation

Ensures that the input dataset satisfies the expected structural and statistical requirements.

- Validates the number of columns.
- Verifies required numerical features.
- Performs statistical feature distribution comparison using the Kolmogorov-Smirnov test.
- Applies Bonferroni correction for multiple statistical comparisons.
- Generates a YAML-based validation report.

The latest execution successfully passed schema validation and detected no statistically significant feature distribution differences between the training and testing datasets under the configured procedure.

### 3. Data Transformation

Prepares raw sensor data for machine learning.

- Handles missing values using SimpleImputer.
- Scales numerical features using RobustScaler.
- Converts categorical target labels into numerical values.
- Handles class imbalance using SMOTETomek.
- Saves the fitted preprocessing pipeline.

Preprocessing is fitted only on training data, and resampling is applied exclusively to the training dataset to reduce data leakage risks and maintain reliable evaluation.

### 4. Model Training

Uses XGBoost to learn relationships between sensor measurements and vehicle failure categories.

The model is trained using the transformed and resampled training dataset.

Hyperparameter optimization is performed using RandomizedSearchCV with three-fold stratified cross-validation.

The tuning experiment evaluates parameters such as:

- Number of estimators.
- Maximum tree depth.
- Learning rate.
- Minimum child weight.
- Subsample ratio.
- Column sampling ratio.
- L1 and L2 regularization.

### 5. Model Evaluation

Evaluates classification performance using:

- Accuracy.
- Precision.
- Recall.
- F1-score.
- Confusion matrix.
- Training-testing performance difference.

The evaluation component also supports comparison between newly trained models and previously accepted models.

### 6. Model Pusher

Stores accepted models in timestamp-based directories for version management.

```text
saved_models/
    model_version/
        model.pkl
```

The saved model contains both the trained classifier and the fitted preprocessing object.

### 7. Prediction Pipeline

Processes newly uploaded sensor data using the latest accepted model.

- Reads the uploaded CSV file.
- Validates the required input features.
- Aligns feature names and ordering.
- Applies the saved preprocessing pipeline.
- Generates predictions using XGBoost.
- Converts numerical predictions into positive and negative labels.
- Displays results through an HTML dashboard.

## Model Performance

The baseline and tuned XGBoost models were evaluated using the cleaned, non-resampled testing dataset.

| Evaluation Metric | Baseline XGBoost | Current Saved Model |
|---|---:|---:|
| Accuracy | 99.06% | 98.96% |
| Precision | 82.67% | 80.49% |
| Recall | 83.50% | 82.50% |
| F1-score | 83.08% | 81.48% |

The hyperparameter tuning experiment achieved a mean cross-validation F1-score of approximately 80.81%.

### Current Model Confusion Matrix

| Actual / Predicted | Negative | Positive |
|---|---:|---:|
| Negative | 6,998 | 40 |
| Positive | 35 | 165 |

The current saved model correctly classified 165 out of 200 APS-related failure records.

Although the application successfully performs end-to-end classification, the model exhibits a training-testing performance gap. Hyperparameter tuning did not outperform the baseline model on the existing testing dataset.

Further experimentation and independent validation are required to improve generalization.

## Project Structure

```text
Sensor-Fault-Detection/
│
├── config/
│   └── schema.yaml
│
├── sensor/
│   ├── components/
│   │   ├── data_ingestion.py
│   │   ├── data_validation.py
│   │   ├── data_transformation.py
│   │   ├── model_trainer.py
│   │   ├── model_evaluation.py
│   │   └── model_pusher.py
│   │
│   ├── configuration/
│   ├── constant/
│   ├── data_access/
│   ├── entity/
│   ├── exception/
│   ├── logger/
│   ├── ml/
│   │   ├── metric/
│   │   └── model/
│   ├── pipeline/
│   │   └── training_pipeline.py
│   └── utils/
│
├── artifact/
├── saved_models/
├── logs/
├── screenshots/
│   ├── swagger_api.png
│   └── prediction_dashboard.png
│
├── main.py
├── get_data.py
├── experiment_model.py
├── tune_model.py
├── requirements.txt
├── env.example.yaml
├── .gitignore
└── README.md
```

The `artifact`, `saved_models` and `logs` directories are generated during application execution.

## How to Run the Project

Before running the project, ensure that Python 3.10, Git and Docker Desktop are installed on your system.

The following instructions are intended for Windows PowerShell.

### Step 1: Clone the Repository

```bash
git clone https://github.com/BhavaniLeela/Sensor-Fault-Detection.git
```

Navigate to the project directory:

```bash
cd Sensor-Fault-Detection
```

### Step 2: Create a Virtual Environment

```powershell
py -3.10 -m venv .venv
```

Activate the virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

Verify the Python version:

```bash
python --version
```

### Step 3: Install the Requirements

Upgrade pip:

```bash
python -m pip install --upgrade pip
```

Install build dependencies required by legacy packages:

```bash
python -m pip install "setuptools<70" wheel "Cython<3"
```

Install PyYAML if required by the legacy dependencies:

```bash
python -m pip install PyYAML==5.4.1 --no-build-isolation
```

Install the project requirements:

```bash
pip install -r requirements.txt
```

Install the file upload dependency:

```bash
pip install python-multipart
```

Check dependency compatibility:

```bash
pip check
```

### Step 4: Configure MongoDB Using Docker

Start Docker Desktop and execute the following command:

```bash
docker run -d --name sensor-mongodb -p 127.0.0.1:27017:27017 -v sensor_mongo_data:/data/db mongo:7
```

Verify that MongoDB is running:

```bash
docker ps
```

If the MongoDB container already exists, start it using:

```bash
docker start sensor-mongodb
```

Verify the database connection:

```bash
docker exec sensor-mongodb mongosh --eval "db.adminCommand({ping:1})"
```

### Step 5: Configure Environment Variables

Create an `env.yaml` file in the project root directory.

```yaml
MONGO_DB_URL: "mongodb://localhost:27017/"
```

For Windows PowerShell:

```powershell
$env:MONGO_DB_URL = "mongodb://localhost:27017/"
$env:ENABLE_S3_SYNC = "false"
```

For Linux or macOS:

```bash
export MONGO_DB_URL="mongodb://localhost:27017/"
export ENABLE_S3_SYNC="false"
```

Disabling S3 synchronization allows the application to run locally without AWS credentials.

Environment configuration files containing sensitive information should not be committed to GitHub.

### Step 6: Load the Dataset into MongoDB

Download the required APS sensor dataset and place it in the location configured in `get_data.py`.

Verify the dataset filename and path before running the ingestion script.

```bash
python get_data.py
```

This script loads historical sensor records into the MongoDB database.

### Step 7: Run the Application Server

```bash
python main.py
```

The FastAPI application will be available at:

```text
http://localhost:8080
```

Access the Swagger API documentation at:

```text
http://localhost:8080/docs
```

### Step 8: Train the Machine Learning Model

Open the Swagger documentation and execute the following endpoint:

```text
GET /train
```

Alternatively, execute:

```powershell
curl.exe -X GET "http://localhost:8080/train"
```

The training endpoint executes the complete machine learning pipeline and saves the accepted model.

Expected successful response:

```text
Training successful! New model accepted and saved.
```

### Step 9: Generate Predictions

Open the Swagger documentation and navigate to:

```text
POST /predict
```

1. Click **Try it out**.
2. Upload a CSV file containing the required sensor readings.
3. Click **Execute**.
4. View the prediction response.

To generate and save the HTML prediction report:

```powershell
curl.exe -X POST "http://localhost:8080/predict" -F "file=@sample_prediction.csv" -o prediction_results.html
```

Open the generated report:

```powershell
Start-Process .\prediction_results.html
```

The application displays the classification results in a formatted HTML dashboard.

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | / | Redirects to Swagger API documentation |
| GET | /train | Executes the complete model training pipeline |
| POST | /predict | Accepts a CSV file and generates predictions |
| GET | /docs | Provides interactive API documentation |

## Application Output

The application provides a prediction dashboard containing summary statistics and individual sensor record classifications.

### Sample Prediction Summary

| Description | Count |
|---|---:|
| Total Records | 10 |
| APS-Related Faults Predicted | 5 |
| No APS-Related Faults Predicted | 5 |

### Sample Prediction Results

| Record | Prediction | Status |
|---|---|---|
| 1 | neg | No APS-related fault predicted |
| 2 | pos | APS-related fault predicted |
| 3 | neg | No APS-related fault predicted |
| 4 | pos | APS-related fault predicted |
| 5 | neg | No APS-related fault predicted |
| 6 | pos | APS-related fault predicted |

These results demonstrate successful batch prediction and dashboard generation during local functional testing.

## Application Screenshots

### 1. FastAPI — Interactive API Documentation

Swagger UI provides an interactive interface for executing the training pipeline and uploading CSV files for prediction. The screenshot shows an earlier API version.

![FastAPI Swagger Documentation](screenshots/swagger_api.png)

### 2. Sensor Fault Detection — Prediction Dashboard

The HTML dashboard displays summary counts and individual record-level classifications generated by the trained model.

![Sensor Fault Detection Dashboard](screenshots/prediction_dashboard.png)

The sample contains 10 records, with five APS-related and five non-APS-related failure predictions. These counts demonstrate functional batch inference, not independent model accuracy.

## Improvements and Contributions

This project extends and improves an existing machine learning repository through practical debugging, experimentation and application customization.

The major improvements include:

- Resolved Python version and dependency compatibility issues.
- Configured MongoDB using Docker for local execution.
- Added protection against repeated dataset insertion.
- Removed 36,188 duplicate sensor records before train-test splitting.
- Implemented reproducible stratified dataset splitting.
- Improved schema validation and statistical feature distribution analysis.
- Corrected preprocessing and resampling logic to reduce data leakage risks.
- Restricted SMOTETomek resampling exclusively to training data.
- Conducted baseline model experimentation and XGBoost hyperparameter tuning.
- Corrected model evaluation logic to use testing data consistently.
- Added detailed performance logging and overfitting warnings.
- Improved model acceptance and version management.
- Resolved input feature mismatch errors during prediction.
- Improved FastAPI training and prediction endpoints.
- Made AWS synchronization optional for local execution.
- Developed a formatted HTML prediction dashboard.
- Successfully tested the complete training and prediction workflows.

## Future Enhancements

- Further model optimization to reduce overfitting.
- Comparison with additional machine learning algorithms.
- Independent model validation using unseen datasets.
- Cost-sensitive learning and classification threshold optimization.
- Development of a responsive React.js frontend.
- Interactive prediction charts and downloadable reports.
- Automated unit and integration testing.
- Continuous model performance and data drift monitoring.
- Complete application containerization using Docker.
- CI/CD automation using GitHub Actions.
- Cloud deployment using AWS infrastructure.

## Conclusion

The Sensor Fault Detection project demonstrates the practical application of machine learning in identifying Air Pressure System related vehicle failures and supporting predictive maintenance.

By integrating data storage, preprocessing, statistical validation, class imbalance handling, model training, evaluation and API-based prediction, the project establishes a complete machine learning workflow from raw sensor data to meaningful classification results.

The integration of MongoDB, XGBoost, FastAPI and Docker provides a modular foundation for developing machine learning-powered industrial applications.

The improvements introduced in this implementation emphasize the importance of data quality, prevention of data leakage, reliable model evaluation and consistency between training and inference.

Although further model optimization, independent validation and production deployment are required, the current implementation successfully demonstrates a functional end-to-end machine learning application and provides a strong foundation for future enhancements.

## Acknowledgements

This project is an extended and customized implementation of an existing Sensor Fault Detection repository.

- **Original Repository:** [Sensor-Fault-Detection](https://github.com/sethusaim/Sensor-Fault-Detection)
- **Dataset:** [APS Failure at Scania Trucks — UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/421/aps+failure+at+scania+trucks)

Credit for the original architecture and initial implementation belongs to the original repository contributors. The modifications focus on improving data quality, evaluation reliability, local execution and application functionality.

## Author

**Bhavani Leela Sela**

Computer Science and Engineering Graduate

Interested in Artificial Intelligence, Machine Learning, Generative AI and MLOps.

- [GitHub](https://github.com/BhavaniLeela)
- [LinkedIn](https://www.linkedin.com/in/bhavanisela/)