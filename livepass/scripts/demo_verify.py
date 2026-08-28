import requests
import os
import argparse

API_URL = os.environ.get("LP_API_URL", "http://127.0.0.1:8000")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("passport_path")
    parser.add_argument("selfie_path")
    args = parser.parse_args()
    passport_path = args.passport_path
    selfie_path = args.selfie_path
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
