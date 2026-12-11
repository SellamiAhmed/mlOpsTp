.PHONY: mlflow mlflow-stop train-runs quality

MLFLOW_URI ?= http://127.0.0.1:5000
MLFLOW_BACKEND ?= sqlite:///mlflow.db
MLFLOW_HOST ?= 127.0.0.1
MLFLOW_PORT ?= 5000
PREFECT_API_URL ?= http://127.0.0.1:4200/api

mlflow:
	@nohup mlflow server \
		--backend-store-uri $(MLFLOW_BACKEND) \
		--host $(MLFLOW_HOST) \
		--port $(MLFLOW_PORT) > mlflow.log 2>&1 &
	@echo "MLflow server started on http://$(MLFLOW_HOST):$(MLFLOW_PORT) (logs: mlflow.log)"

mlflow-stop:
	@pkill -f "mlflow server" || true
	@echo "MLflow server stopped."

train-runs:
	@MLFLOW_TRACKING_URI=$(MLFLOW_URI) PREFECT_API_URL=$(PREFECT_API_URL) \
		python pipeline_prefect.py --flow train --n-estimators 50 --max-depth 6 --run-name rf-n50-d6 --no-sync
	@MLFLOW_TRACKING_URI=$(MLFLOW_URI) PREFECT_API_URL=$(PREFECT_API_URL) \
		python pipeline_prefect.py --flow train --n-estimators 100 --max-depth 10 --run-name rf-n100-d10 --no-sync
	@MLFLOW_TRACKING_URI=$(MLFLOW_URI) PREFECT_API_URL=$(PREFECT_API_URL) \
		python pipeline_prefect.py --flow train --n-estimators 200 --run-name rf-n200-none --no-sync

quality:
	@black --line-length=100 streamlit_app.py app.py pipeline_prefect.py model_pipeline.py test_model_pipeline.py
	@flake8 --max-line-length=100 streamlit_app.py app.py pipeline_prefect.py model_pipeline.py
	@python -m bandit -q streamlit_app.py app.py pipeline_prefect.py model_pipeline.py
	@python -m pytest -v

