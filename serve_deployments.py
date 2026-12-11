from prefect import serve
from prefect.client.schemas.schedules import CronSchedule

from pipeline_prefect import (
    all_flow,
    clean_flow,
    code_flow,
    evaluate_flow,
    install_flow,
    mlflow_flow,
    predict_flow,
    train_flow,
)


def main() -> None:
    deployments = [
        all_flow.to_deployment(
            name="all-daily-0200-tunis",
            schedules=[CronSchedule(cron="0 2 * * *", timezone="Africa/Tunis")],
            parameters={"sync_git": False},
        ),
        train_flow.to_deployment(
            name="train-monday-0300-tunis",
            schedules=[CronSchedule(cron="0 3 * * 1", timezone="Africa/Tunis")],
        ),
        predict_flow.to_deployment(
            name="predict-hourly-tunis",
            schedules=[CronSchedule(cron="0 * * * *", timezone="Africa/Tunis")],
        ),
        evaluate_flow.to_deployment(name="evaluate-on-demand"),
        install_flow.to_deployment(name="install-on-demand"),
        clean_flow.to_deployment(name="clean-on-demand"),
        code_flow.to_deployment(name="code-on-demand"),
        mlflow_flow.to_deployment(name="mlflow-on-demand"),
    ]
    serve(*deployments)


if __name__ == "__main__":
    main()
