import os
from dotenv import load_dotenv
from langsmith import Client

load_dotenv(override=True)
key = os.getenv("LANGSMITH_API_KEY") or os.getenv("LANGCHAIN_API_KEY")

for region in ["", "eu.", "apac.", "aws."]:
    url = f"https://{region}api.smith.langchain.com"
    try:
        list(Client(api_url=url, api_key=key).list_projects(limit=1))
        print("WORKS:", url)
    except Exception as e:
        print("failed:", url, type(e).__name__)
