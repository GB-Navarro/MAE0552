"""Coletores independentes -> CSV com esquema comum:
source,id,event,question,close_ts,sched_end_ts,volume,y,m24
m24 = ultimo preco YES observado em (close-24h-6h, close-24h]; close = fechamento efetivo.
Uso: python collect.py {poly|kalshi} OUT.csv [N_MAX]
"""
import sys, json, time, random, csv, calendar, datetime as dt, urllib.request as u, urllib.error, urllib.parse

UA = {"User-Agent": "research-client"}
random.seed(7)


def get(url, tries=4):
    for i in range(tries):
        try:
            return json.load(u.urlopen(u.Request(url, headers=UA), timeout=40))
        except urllib.error.HTTPError as e:
            if e.code == 429:
                time.sleep(3 * (i + 1)); continue
            if e.code in (400, 404):
                return None
            time.sleep(1)
        except Exception:
            time.sleep(1 + i)
    return None


def iso(s):
    s = s.replace("Z", "+00:00").replace(" ", "T")
    if len(s) > 3 and s[-3] in "+-" and ":" not in s[-3:]:
        s += ":00"
    return dt.datetime.fromisoformat(s).timestamp()


def poly(nmax):
    rows = []
    months = []
    y, m = 2023, 3
    while (y, m) <= (2026, 9):
        months.append((y, m)); m += 1
        if m == 13: y, m = y + 1, 1
    per = max(5, nmax // len(months))
    for (y, m) in months:
        ny, nm = (y, m + 1) if m < 12 else (y + 1, 1)
        cand = []
        for off in range(0, 600, 100):
            q = (f"https://gamma-api.polymarket.com/markets?closed=true&limit=100&offset={off}"
                 f"&end_date_min={y}-{m:02d}-01&end_date_max={ny}-{nm:02d}-01&volume_num_min=10000")
            g = get(q)
            if not g: break
            cand += g
            if len(g) < 100: break
        ok = []
        for x in cand:
            try:
                outs = json.loads(x["outcomes"]); pr = [float(v) for v in json.loads(x["outcomePrices"])]
                if outs != ["Yes", "No"] or sorted(pr) != [0.0, 1.0]: continue
                if not x.get("closedTime") or not x.get("clobTokenIds"): continue
                ok.append(x)
            except Exception:
                continue
        random.shuffle(ok)
        got = 0
        for x in ok:
            if got >= per: break
            close = iso(x["closedTime"]); tok = json.loads(x["clobTokenIds"])[0]
            t1 = int(close - 86400); t0 = t1 - 6 * 3600
            ph = get(f"https://clob.polymarket.com/prices-history?market={tok}&startTs={t0}&endTs={t1}&fidelity=60")
            h = (ph or {}).get("history") or []
            if not h: continue
            ev = (x.get("events") or [{}])[0].get("id", x["id"])
            rows.append(dict(source="poly", id=x["id"], event=ev, question=x["question"], close_ts=int(close),
                             sched_end_ts=int(iso(x["endDate"])) if x.get("endDate") else "",
                             volume=x.get("volumeNum"), y=int(float(json.loads(x["outcomePrices"])[0]) == 1.0), m24=h[-1]["p"]))
            got += 1
            time.sleep(0.15)
        print("poly", y, m, len(cand), len(ok), got, flush=True)
    return rows


def kalshi(nmax):
    base = "https://api.elections.kalshi.com/trade-api/v2/historical"
    pool, cur = [], ""
    for page in range(80):
        k = get(f"{base}/markets?limit=1000&mve_filter=exclude" + (f"&cursor={cur}" if cur else ""))
        if not k: break
        for x in k["markets"]:
            if x["result"] not in ("yes", "no"): continue
            try:
                ct, ot = iso(x["close_time"]), iso(x["open_time"])
                vol = float(x["volume_fp"])
            except Exception:
                continue
            if ot > ct - 86400 - 6 * 3600 or vol < 1000: continue
            pool.append((x, ct, vol))
        cur = k.get("cursor")
        print("kalshi page", page, len(pool), flush=True)
        if not cur: break
    random.shuffle(pool)
    rows = []
    for x, ct, vol in pool:
        if len(rows) >= nmax: break
        t1 = int(ct - 86400); t0 = t1 - 6 * 3600
        c = get(f"{base}/markets/{x['ticker']}/candlesticks?start_ts={t0}&end_ts={t1}&period_interval=60")
        cs = [z for z in ((c or {}).get("candlesticks") or []) if (z.get("price") or {}).get("close") not in (None, "")]
        if not cs: continue
        rows.append(dict(source="kalshi", id=x["ticker"], event=x["event_ticker"], question=x.get("title", ""),
                         close_ts=int(ct), sched_end_ts=int(iso(x["expected_expiration_time"])) if x.get("expected_expiration_time") else "",
                         volume=vol, y=int(x["result"] == "yes"), m24=float(cs[-1]["price"]["close"])))
        time.sleep(0.1)
    return rows


def kalshi_macro(nmax):
    base = "https://api.elections.kalshi.com/trade-api/v2/historical"
    pool = []
    for ser in ["KXCPI", "KXFED", "KXGDP", "KXPAYROLLS", "KXFEDDECISION"]:
        k = get(f"{base}/markets?limit=1000&series_ticker={ser}")
        for x in (k or {}).get("markets", []):
            if x["result"] not in ("yes", "no"): continue
            try:
                ct, ot = iso(x["close_time"]), iso(x["open_time"]); vol = float(x["volume_fp"])
            except Exception:
                continue
            if ot > ct - 86400 - 6 * 3600 or vol < 100: continue
            pool.append((x, ct, vol))
        print("macro", ser, len(pool), flush=True)
    rows = []
    for x, ct, vol in pool:
        t1 = int(ct - 86400); t0 = t1 - 6 * 3600
        c = get(f"{base}/markets/{x['ticker']}/candlesticks?start_ts={t0}&end_ts={t1}&period_interval=60")
        cs = [z for z in ((c or {}).get("candlesticks") or []) if (z.get("price") or {}).get("close") not in (None, "")]
        if not cs: continue
        rows.append(dict(source="kalshi_macro", id=x["ticker"], event=x["event_ticker"], question=x.get("title", ""),
                         close_ts=int(ct), sched_end_ts=int(iso(x["expected_expiration_time"])) if x.get("expected_expiration_time") else "",
                         volume=vol, y=int(x["result"] == "yes"), m24=float(cs[-1]["price"]["close"])))
        time.sleep(0.1)
    return rows


if __name__ == "__main__":
    src, out = sys.argv[1], sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 1500
    rows = {"poly": poly, "kalshi": kalshi, "kalshi_macro": kalshi_macro}[src](n)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["source", "id", "event", "question", "close_ts", "sched_end_ts", "volume", "y", "m24"])
        w.writeheader(); w.writerows(rows)
    print("DONE", src, len(rows))
