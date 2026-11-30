import os
import requests

BASE_URL = os.getenv("LAB11_BASE_URL", "http://127.0.0.1:8003")
EMAIL = os.getenv("LAB11_EMAIL")
PASSWORD = os.getenv("LAB11_PASSWORD")

if not EMAIL or not PASSWORD:
    raise RuntimeError(
        "Set LAB11_EMAIL and LAB11_PASSWORD environment variables first."
    )

QUESTIONS = [
    "What is the primary purpose of this API service?",
    "How are user passwords stored securely in the database?",
    "What is the expiration duration of a JWT access token?",
    "Which endpoints require Bearer token authentication?",
    "How does the Redis cache handle user profile updates and deletions?",
    "What information is recorded in the RequestLog audit table?",
    "Which file formats are supported for RAG document ingestion?",
    "What chunk size and overlap settings are used when splitting documents?",
    "How does the system prevent hallucinations when context is missing?",
    "What is the current stock price of NVIDIA?",
]


def main():
    session = requests.Session()

    login_response = session.post(
        f"{BASE_URL}/login",
        data={
            "username": EMAIL,
            "password": PASSWORD,
        },
        timeout=30,
    )
    login_response.raise_for_status()

    token = login_response.json()["access_token"]
    session.headers.update({
        "Authorization": f"Bearer {token}"
    })

    print(f"Running {len(QUESTIONS)} RAG evaluation questions...\n")

    for index, question in enumerate(QUESTIONS, start=1):
        try:
            response = session.post(
                f"{BASE_URL}/rag/ask",
                json={
                    "question": question,
                    "top_k": 3,
                },
                timeout=90,
            )

            print(f"Question {index}: {question}")
            print(f"HTTP Status: {response.status_code}")

            if response.ok:
                print(f"Response: {response.json()}")
            else:
                print(f"Error: {response.text}")

        except requests.RequestException as exc:
            print(f"Request failed: {exc}")

        print("-" * 70)


if __name__ == "__main__":
    main()