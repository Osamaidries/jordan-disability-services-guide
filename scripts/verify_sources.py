"""Verify live reachability of all official source URLs in data/sources_manifest.json."""

from __future__ import annotations

import json
import ssl
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = PROJECT_ROOT / "data" / "sources_manifest.json"


def check_url(url: str, timeout: int = 20) -> tuple[bool, str]:
    ctx = ssl.create_default_context()
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (compatible; JordanServicesGuideVerifier/1.0)"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
            return True, f"HTTP {resp.status} (Date: {resp.headers.get('Date', 'n/a')})"
    except urllib.error.HTTPError as exc:
        return False, f"HTTP {exc.code}: {exc.reason}"
    except Exception as exc:  # noqa: BLE001
        return False, str(exc)


def main() -> int:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    print(f"Verifying {len(manifest['documents'])} curated official sources...")
    print(f"Timestamp (UTC): {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%SZ')}\n")

    failures = 0
    for doc in manifest["documents"]:
        ok, detail = check_url(doc["source_url"])
        status = "OK  " if ok else "FAIL"
        print(f"[{status}] {doc['doc_id']:28s} | {detail}")
        if not ok:
            failures += 1
            print(f"       URL: {doc['source_url']}")

    print(f"\nSummary: {len(manifest['documents']) - failures}/{len(manifest['documents'])} official sources reachable.")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
