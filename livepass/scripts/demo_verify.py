import requests
import os

API_URL = os.environ.get("LP_API_URL", "http://127.0.0.1:8000")


def main():
    passport_path = "data_samples/passport_sample.jpg"
    selfie_path = "data_samples/selfie_sample.mp4"
    with open(passport_path, "rb") as f1, open(selfie_path, "rb") as f2:
        files = {
            "passport_image": (os.path.basename(passport_path), f1, "image/jpeg"),
            "selfie_video": (os.path.basename(selfie_path), f2, "video/mp4"),
        }
        resp = requests.post(f"{API_URL}/verify", files=files)
        print(resp.status_code)
        print(resp.json())


if __name__ == "__main__":
    main()
