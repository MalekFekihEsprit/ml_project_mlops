from pipeline_prefect import all_flow, train_flow, evaluate_flow, code_quality_flow, api_flow, cd_flow

if __name__ == "__main__":
    all_flow.serve(
        name="ml-pipeline-all-deployment",
        cron="0 2 * * *",
        tags=["full-pipeline", "mlops"]
    )
    
    train_flow.serve(
        name="ml-pipeline-train-deployment",
        cron="0 3 * * *",
        tags=["training", "mlops"]
    )
    
    evaluate_flow.serve(
        name="ml-pipeline-evaluate-deployment",
        cron="0 4 * * *",
        tags=["evaluation", "mlops"]
    )
    
    code_quality_flow.serve(
        name="ml-pipeline-code-deployment",
        cron="0 1 * * *",
        tags=["code-quality", "mlops"]
    )
    
    api_flow.serve(
        name="ml-pipeline-api-deployment",
        tags=["api", "mlops"]
    )

    cd_flow.serve(
        name="ml-pipeline-cd-deployment",
        tags=["cd", "mlops"]
    )
