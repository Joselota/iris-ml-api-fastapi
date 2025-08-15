import os, json, httpx

URL = os.getenv("API_URL", "http://127.0.0.1:8000")

PAYLOADS = [
    {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2},
    {"sepal_length": 6.0, "sepal_width": 2.2, "petal_length": 4.0, "petal_width": 1.3},
    {"sepal_length": 6.8, "sepal_width": 3.0, "petal_length": 5.5, "petal_width": 2.1},
]

def main():
    print("URL:", URL)
    with httpx.Client(timeout=30) as c:
        for i, p in enumerate(PAYLOADS, 1):
            r = c.post(f"{URL}/predict", json=p)
            print(f"\n--- Request #{i} ---")
            print("Enviado:", json.dumps(p, ensure_ascii=False))
            print("Status:", r.status_code)
            print("Respuesta:", r.text)

if __name__ == "__main__":
    main()
