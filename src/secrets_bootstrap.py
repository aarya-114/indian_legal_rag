import json
import os

import boto3
import uvicorn

SECRET_ID = "indian-legal-rag/credentials"
AWS_REGION = "ap-south-1"

SECRET_KEYS = (
    "GROQ_API_KEY",
    "GROQ_JUDGE_API_KEY",
    "HF_TOKEN",
    "DATABASE_URL",
)


def load_secrets() -> None:
    client = boto3.client("secretsmanager", region_name=AWS_REGION)
    response = client.get_secret_value(SecretId=SECRET_ID)
    secret_values = json.loads(response["SecretString"])

    for key in SECRET_KEYS:
        value = secret_values.get(key)
        if value:
            os.environ[key] = value


if __name__ == "__main__":
    load_secrets()
    uvicorn.run(
        "src.api.main:app",
        host="0.0.0.0",
        port=8000,
    )
