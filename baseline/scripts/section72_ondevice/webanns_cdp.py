#!/usr/bin/env python3

import argparse
import itertools
import json
import sys
import urllib.request
from websocket import create_connection


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("port", type=int)
    ap.add_argument("origin")
    ap.add_argument("expression")
    ap.add_argument("--timeout", type=float, default=1800)
    ap.add_argument("--method", default="Runtime.evaluate")
    ap.add_argument("--expression-file")
    a = ap.parse_args()
    if a.expression_file:
        with open(a.expression_file, encoding="utf-8") as f:
            a.expression = f.read()
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
        f"http://127.0.0.1:{a.port}/json/list", timeout=5
    ) as f:
        pages = json.load(f)
    page = next(p for p in pages if p["type"] == "page" and p["url"].startswith(a.origin))
    ws = create_connection(page["webSocketDebuggerUrl"], timeout=a.timeout, suppress_origin=True)
    params = (
        {"expression": a.expression, "awaitPromise": True, "returnByValue": True, "userGesture": True}
        if a.method == "Runtime.evaluate"
        else {}
    )
    command = {"id": 1, "method": a.method, "params": params}
    ws.send(json.dumps(command))
    for _ in itertools.count():
        packet = json.loads(ws.recv())
        if packet.get("id") != 1:
            continue
        if "error" in packet or "exceptionDetails" in packet.get("result", {}):
            print(json.dumps(packet, ensure_ascii=False), file=sys.stderr)
            return 1
        result = packet["result"]
        print(
            json.dumps(
                result["result"].get("value") if a.method == "Runtime.evaluate" else result,
                ensure_ascii=False,
            )
        )
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
