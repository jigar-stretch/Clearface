import os
import json
import time
import requests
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
        data = resp.json()

    out_dir = os.path.join("outputs", "last_run")
    os.makedirs(out_dir, exist_ok=True)
    report_path = os.path.join(out_dir, "report.md")

    with open(os.path.join(out_dir, "response.json"), "w") as f:
        json.dump(data, f, indent=2)

    lines = [
        "# LivePass Report",
        f"Generated: {time.ctime()}",
        "",
        "## Decision",
        f"- Decision: {data.get('decision')}",
        f"- Reasons: {', '.join(data.get('reasons', []))}",
        "",
        "## AI Forgery",
        f"- EXIF: {data['ai_forgery'].get('exif_present')}",
        f"- Sharpness: {data['ai_forgery'].get('sharpness')}",
        f"- Edge density: {data['ai_forgery'].get('edge_density')}",
        f"- Risk: {data['ai_forgery'].get('risk')}",
        "",
        "## Artifacts",
        f"- Rectified: {data['artifacts'].get('rectified_passport')}",
        f"- Passport face: {data['artifacts'].get('passport_face_crop')}",
        f"- Best selfie frame: {data['artifacts'].get('selfie_best_frame')}",
    ]

    with open(report_path, "w") as f:
        f.write("\n".join(lines))

    print(f"Report written to {report_path}")


if __name__ == "__main__":
    main()
