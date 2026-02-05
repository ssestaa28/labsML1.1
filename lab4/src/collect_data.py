import argparse
import json
import time
from typing import Dict, Any, Iterator

import requests
from tqdm import tqdm

from .utils import load_config, ensure_dir


API = "https://store.steampowered.com/appreviews/{appid}"


def fetch_batches(
    appid: int,
    language: str,
    filter_: str,
    review_type: str,
    purchase_type: str,
    num_per_page: int,
    sleep_sec: float,
) -> Iterator[Dict[str, Any]]:
    cursor = "*"
    session = requests.Session()
    headers = {"User-Agent": "nlp-lab/1.0 (dataset collection)"}

    while True:
        params = {
            "json": 1,
            "cursor": cursor,
            "language": language,
            "filter": filter_,
            "review_type": review_type,
            "purchase_type": purchase_type,
            "num_per_page": num_per_page,
        }
        r = session.get(API.format(appid=appid), params=params, headers=headers, timeout=30)
        r.raise_for_status()
        payload = r.json()

        if payload.get("success") != 1:
            break

        reviews = payload.get("reviews", [])
        yield payload

        if not reviews:
            break

        cursor = payload.get("cursor", "")
        time.sleep(max(0.0, sleep_sec))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    args = ap.parse_args()

    cfg = load_config(args.config)
    dcfg = cfg["data"]

    ensure_dir(dcfg["out_dir"])
    out_path = f"{dcfg['out_dir']}/{dcfg['raw_file']}"

    written = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for batch in tqdm(
            fetch_batches(
                appid=int(dcfg["appid"]),
                language=str(dcfg["language"]),
                filter_=str(dcfg["filter"]),
                review_type=str(dcfg["review_type"]),
                purchase_type=str(dcfg["purchase_type"]),
                num_per_page=int(dcfg["num_per_page"]),
                sleep_sec=float(dcfg["sleep_sec"]),
            ),
            desc="Downloading",
        ):
            for rev in batch.get("reviews", []):
                f.write(json.dumps(rev, ensure_ascii=False) + "\n")
                written += 1
                if written >= int(dcfg["max_reviews"]):
                    break
            if written >= int(dcfg["max_reviews"]):
                break

    print(f"Saved {written} reviews to {out_path}")


if __name__ == "__main__":
    main()
