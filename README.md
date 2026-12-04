# House Price Prediction using KNN

A machine learning web application that estimates house prices using **K-Nearest Neighbors (KNN) Regression**. The trained model is served through a **FastAPI** backend and a simple browser-based interface. The project also includes Docker configuration and is deployed on **Render**.

## 🌐 Live Demo

Try the deployed application here:

**[House Price Predictor – Live on Render](https://house-price-knn-api-yo1t.onrender.com/)**

Enter the property details in the web interface to get an estimated house price. The live application provides inputs for area, bedrooms, bathrooms, stories, and parking spaces.

- **Live application:** https://house-price-knn-api-yo1t.onrender.com/
- **API documentation:** https://house-price-knn-api-yo1t.onrender.com/docs
- **Health endpoint:** https://house-price-knn-api-yo1t.onrender.com/health

## Features

- Predicts a house price from its area, bedrooms, bathrooms, stories, and parking spaces.
- Uses a Scikit-learn pipeline with `StandardScaler` and `KNeighborsRegressor`.
- Provides a web interface at the root route (`/`).
- Exposes REST API endpoints for predictions and health checks.
- Supports Docker and Docker Compose.

## Tech Stack

- Python
- Pandas
- Scikit-learn
- FastAPI
- Pydantic
- Uvicorn
- Joblib
- Docker and Docker Compose
- HTML, CSS, and JavaScript (frontend served by FastAPI)

## Machine Learning Workflow

The training script (`train_model.py`) performs the following steps:

1. Loads the `Housing.csv` dataset.
2. Uses the following input features:
   - `area`
   - `bedrooms`
   - `bathrooms`
   - `stories`
   - `parking`
3. Uses `price` as the target variable.
4. Splits the data into training and testing sets (80% training and 20% testing, with `random_state=42`).
5. Builds a Scikit-learn pipeline containing `StandardScaler` and `KNeighborsRegressor(n_neighbors=5)`.
6. Trains the model and evaluates it using Mean Absolute Error (MAE).
7. Saves the trained pipeline and feature names to `house_price_model.joblib`.

The scaler is part of the saved pipeline, so the same feature scaling is applied when the API makes predictions.

## Repository Structure

```text
-house-price-knn-api/
├── Housing.csv                # Housing dataset
├── train_model.py             # Model training and evaluation
├── main.py                    # FastAPI application and web interface
├── house_price_model.joblib   # Saved model pipeline and feature names
├── model.joblib               # Additional model artifact in the repository
├── requirements.txt           # Python dependencies
├── Dockerfile                 # Docker image configuration
├── docker-compose.yml          # Docker Compose configuration
├── .dockerignore
└── .gitignore
```

## Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/prabjot-singh-cse/-house-price-knn-api.git
cd -house-price-knn-api
```

### 2. Create and activate a virtual environment (recommended)

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Start the application

The repository includes the trained model file, so you can start the API directly:

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

Open the application in your browser:

- Web application: http://localhost:8000/
- Interactive API documentation: http://localhost:8000/docs
- Health check: http://localhost:8000/health

## Retrain the Model

To train the model again using the included dataset, run:

```bash
python train_model.py
```

The script prints the dataset row count and Mean Absolute Error, then saves the trained pipeline to `house_price_model.joblib`. Restart the API after retraining so it loads the updated model.

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Serves the house price prediction web interface. |
| `GET` | `/health` | Returns the API health status. |
| `POST` | `/predict` | Predicts a house price from the supplied house features. |

### Prediction request

Send a `POST` request to `/predict` with a JSON body:

```json
{
  "area": 5000,
  "bedrooms": 3,
  "bathrooms": 2,
  "stories": 2,
  "parking": 1
}
```

Example response shape:

```json
{
  "predicted_price": 0.0
}
```

The value shown above is only a format example. The actual predicted price is calculated by the trained model.

### Health check response

`GET /health` returns:

```json
{
  "status": "ok"
}
```

## Deployment on Render

The application is deployed on [Render](https://render.com/). You can access the live house price prediction interface using the link in the **Live Demo** section above.

To deploy your own instance on Render:

1. Push the project files to a GitHub repository.
2. In Render, create a new **Web Service** and connect the repository.
3. Select the Python environment and configure the build command to install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Set the start command to:

   ```bash
   uvicorn main:app --host 0.0.0.0 --port $PORT
   ```

5. Deploy the service and open the generated Render URL.

Make sure the trained model file required by the API is included in the repository or is generated during deployment.

## Run with Docker Compose

Make sure Docker Desktop or Docker Engine with the Compose plugin is installed and running. From the project directory, execute:

```bash
docker compose up --build
```

Then visit http://localhost:8000/.

To stop the container:

```bash
docker compose down
```

## Model Evaluation

The training script reports **Mean Absolute Error (MAE)** on the test set. MAE is the average absolute difference between the actual house prices and the model's predictions. A lower MAE indicates smaller average prediction errors on that test set.

## Future Improvements

- Tune the number of neighbors (`K`) and compare distance metrics.
- Evaluate additional regression metrics such as RMSE and R².
- Experiment with additional relevant housing features.
- Compare KNN with other regression algorithms.
- Add automated tests and improve deployment monitoring.

## Author

**Prabjot Singh**  
GitHub: [@prabjot-singh-cse](https://github.com/prabjot-singh-cse)

## Repository

[House Price Prediction KNN API](https://github.com/prabjot-singh-cse/-house-price-knn-api)
