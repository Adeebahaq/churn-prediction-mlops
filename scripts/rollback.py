import argparse
import os
import sys

from dotenv import load_dotenv

load_dotenv()

import mlflow  
import requests 
from mlflow.exceptions import MlflowException  
from mlflow.tracking import MlflowClient  

MODEL_NAME = os.getenv("MODEL_NAME", "telco_churn_classifier")
ALIAS = "production"


def fail(msg: str, code: int = 1):
    print(f"ERROR: {msg}")
    sys.exit(code)


def main():
    parser = argparse.ArgumentParser(description="Roll back the production model alias.")
    parser.add_argument("--to", type=int, help="target version (default: highest version below the current one)")
    parser.add_argument("--dry-run", action="store_true", help="show the change without making it")
    parser.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
    parser.add_argument("--reload-url", help="API reload endpoint to call after the change")
    args = parser.parse_args()

    uri = os.getenv("MLFLOW_TRACKING_URI")
    if not uri:
        fail("MLFLOW_TRACKING_URI is not set (check your .env).")
    mlflow.set_tracking_uri(uri)
    client = MlflowClient()

    try:
        versions = sorted(int(v.version) for v in client.search_model_versions(f"name='{MODEL_NAME}'"))
    except MlflowException as exc:
        fail(f"Could not read the registry: {exc}")
    if not versions:
        fail(f"No versions found for model '{MODEL_NAME}'.")

    try:
        current = int(client.get_model_version_by_alias(MODEL_NAME, ALIAS).version)
    except MlflowException:
        current = None

    if args.to is not None:
        target = args.to
        if target not in versions:
            fail(f"Version {target} does not exist. Available: {versions}")
    else:
        older = [v for v in versions if current is None or v < current]
        if not older:
            fail(f"No version older than {current} to roll back to. Available: {versions}")
        target = older[-1]

    print(f"Model:             {MODEL_NAME}")
    print(f"Available:         {versions}")
    print(f"Current production: {current}")
    print(f"Target:            {target}")

    if current == target:
        print("Production already points to that version. Nothing to do.")
        return
    if args.dry_run:
        print("Dry run: no changes made.")
        return
    if not args.yes and input(f"Point '{ALIAS}' to version {target}? [y/N] ").strip().lower() != "y":
        print("Cancelled.")
        return

    client.set_registered_model_alias(MODEL_NAME, ALIAS, str(target))
    now = int(client.get_model_version_by_alias(MODEL_NAME, ALIAS).version)
    if now != target:
        fail(f"Alias check failed: production is {now}, expected {target}.")
    print(f"Done. '{ALIAS}' now points to version {target} (was {current}).")

    if args.reload_url:
        try:
            r = requests.post(args.reload_url, headers={"X-API-Key": os.getenv("API_KEY", "")}, timeout=30)
            print(f"API reload: HTTP {r.status_code} {r.text.strip()}")
        except requests.RequestException as exc:
            print(f"API reload failed ({type(exc).__name__}). Restart the API to pick up the change.")
    else:
        print("The API keeps the old model until it reloads. Use --reload-url or restart it.")


if __name__ == "__main__":
    main()