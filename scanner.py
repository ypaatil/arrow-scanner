#!/usr/bin/env python3
"""
Daily last-arrow + 15m same-direction arrow scanner (free, no TradingView alerts).

Logic (ported from the Order Blocks indicator):
  1. Daily chart: find the LAST arrow (up = bullish OB retest, down = bearish OB retest).
  2. 15m chart: if ARROWS_IN_ROW arrows of the SAME direction appear in a row
     (no opposite arrow between) AND that direction equals the daily last arrow -> email.

Usage:
  python scanner.py            # scan and send emails
  python scanner.py --dry      # scan and print only (no email, no state change)
  python scanner.py --test     # send a test email
"""
import argparse
import json
import os
import smtplib
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from email.message import EmailMessage

import numpy as np
import pandas as pd

# ----------------------------- SETTINGS ------------------------------------
# Yahoo Finance symbols. Forex pairs end in =X (EURUSD=X, GBPUSD=X, USDJPY=X ...)
# Gold spot is XAUUSD=X; if Yahoo has no data for it, the scanner falls back to GC=F (gold futures).
SYMBOLS = ["XAUUSD=X", "EURUSD=X", "GBPUSD=X", "USDJPY=X"]
FALLBACKS = {"XAUUSD=X": "GC=F"}

# The list of symbols is read from the file symbols.txt (one per line). SYMBOLS above is only
# used if symbols.txt is missing or empty.

# How the DAILY candle is built. TradingView forex daily candles close at 17:00 New York
# (most brokers). Yahoo's own daily candles use a different cut-off, so by default we build
# the daily candle from 1-hour data with a 17:00 New York cut-off.
# "auto" = forex/gold (symbols ending in =X or =F) use the 17:00 New York cut-off,
#          everything else (NSE stocks, crypto) uses Yahoo's own daily candle  (recommended)
# "ny17" = always 17:00 New York cut-off    "yahoo" = always Yahoo's own daily candle
DAILY_MODE = "auto"
DAILY_ROLLOVER_HOUR_NY = 17

SWING_LEN = 5            # same as indicator "Swing Length"
INVALIDATION = "Wick"    # "Wick" or "Close", same as indicator
# The two schedulers (stocks and forex) set these through environment variables in their .yml file.
ARROWS_IN_ROW = int(os.environ.get("ARROWS_IN_ROW", "2"))              # same-direction arrows needed
USE_DAILY_FILTER = os.environ.get("DAILY_FILTER", "1") == "1"          # require the daily last arrow to match
TIMEFRAME = os.environ.get("TIMEFRAME", "15m")                         # "15m" or "1h" chart to scan
TF_MIN = 60 if TIMEFRAME == "1h" else 15                              # candle length in minutes
TF_PERIOD = "730d" if TIMEFRAME == "1h" else "60d"                    # how much history Yahoo gives
WORKERS = int(os.environ.get("WORKERS", "1"))                          # symbols checked at the same time
SYMBOLS_FILE = os.environ.get("SYMBOLS_FILE", "symbols.txt")           # list of symbols to scan
ALERT_PREFIX = os.environ.get("ALERT_PREFIX", "Arrow alert")           # start of the email subject
LOOKBACK_BARS = int(os.environ.get("LOOKBACK_BARS", "3"))  # only alert for arrows from the newest N candles
STATE_FILE = os.environ.get("STATE_FILE", "state.json")

# Match what you SEE on the TradingView chart (Fast3 indicator):
ONLY_VISIBLE_ARROWS = True  # count only arrows the indicator would actually draw
NEAREST_OBS = 3             # same as indicator "Show Nearest"
HIST_BARS = 500             # same as indicator "History Bars To Scan"

STATUS = []  # one readable line per symbol, filled by analyze() (used by the test/status email)

BINS = 40
MAX_OBS = 50
RETEST_GAP = 4
# ---------------------------------------------------------------------------


def pretty(sym):
    """Readable name for emails, e.g. XAUUSD=X -> Gold (XAUUSD), RELIANCE.NS -> RELIANCE."""
    special = {"XAUUSD=X": "Gold (XAUUSD)", "GC=F": "Gold Futures (GC)",
               "XAGUSD=X": "Silver (XAGUSD)", "^NSEI": "Nifty 50", "^NSEBANK": "Bank Nifty",
               "HYPE32196-USD": "HYPE (Hyperliquid)"}
    if sym in special:
        return special[sym]
    for suffix in ("=X", ".NS", ".BO", "-USD"):
        if sym.endswith(suffix):
            return sym[: -len(suffix)]
    return sym


def find_poc(h, l, frm, to):
    """Most-touched price level between bars frm..to (same as the indicator's POC engine)."""
    if frm is None or to is None or to - frm <= 0:
        return None
    seg_l = l[frm:to + 1]
    seg_h = h[frm:to + 1]
    min_p, max_p = seg_l.min(), seg_h.max()
    if not (min_p < max_p):
        return None
    step = (max_p - min_p) / BINS
    if step <= 0:
        return None
    diff = np.zeros(BINS)
    for lo, hi in zip(seg_l, seg_h):
        s = int(np.floor((lo - min_p) / step))
        e = int(np.floor((hi - min_p) / step))
        s = min(max(s, 0), BINS - 1)
        e = min(max(e, 0), BINS - 1)
        diff[s] += 1
        if e + 1 < BINS:
            diff[e + 1] -= 1
    run, best, best_bin = 0.0, 0.0, 0
    for k in range(BINS):
        run += diff[k]
        if run > best:
            best, best_bin = run, k
    return min_p + (best_bin + 0.5) * step


def has_gap(h, l, a, b, is_bull):
    lo_i, hi_i = min(a, b), max(a, b)
    for x in range(lo_i + 1, hi_i + 1):
        if is_bull:
            if l[x] > h[x - 1]:
                return True
        else:
            if h[x] < l[x - 1]:
                return True
    return False


def make_zone(h, l, frm, to, is_bull):
    poc = find_poc(h, l, frm, to)
    if poc is None:
        return None
    if not np.any((l[frm:to + 1] <= poc) & (h[frm:to + 1] >= poc)):
        return None
    best, run = None, None
    for idx in range(to, frm - 1, -1):
        hi, lo = h[idx], l[idx]
        if is_bull:
            run = lo if run is None else min(run, lo)
            if lo <= poc <= hi and lo == run:
                best = idx
        else:
            run = hi if run is None else max(run, hi)
            if lo <= poc <= hi and hi == run:
                best = idx
    if best is None or has_gap(h, l, best, to, is_bull):
        return None
    return float(h[best]), float(l[best])


def overlaps_active(obs, top, bottom):
    for ob in obs:
        if ob["active"] and top >= ob["bottom"] and bottom <= ob["top"]:
            return True
    return False


def prune(obs):
    while len(obs) > MAX_OBS:
        for j in range(len(obs) - 1, -1, -1):
            if not obs[j]["active"]:
                obs.pop(j)
                break
        else:
            obs.pop()


def nearest_active(obs, want_bull, price, k):
    """Indexes of the k active zones of one side nearest to price (like the indicator's pickNearest)."""
    cands = []
    for idx, ob in enumerate(obs):
        if ob["bull"] == want_bull and ob["active"]:
            if price > ob["top"]:
                d = price - ob["top"]
            elif price < ob["bottom"]:
                d = ob["bottom"] - price
            else:
                d = 0.0
            cands.append((d, idx))
    cands.sort()
    return {idx for _, idx in cands[:k]}


def run_engine(o, h, l, c, swing_len=SWING_LEN, inv=INVALIDATION,
               hist_bars=HIST_BARS, nearest=NEAREST_OBS, only_visible=ONLY_VISIBLE_ARROWS):
    """Returns (ev, last): ev[i] = arrow direction confirmed on bar i (1 up, -1 down, 0 none);
    last[i] = last arrow direction up to bar i. The arrow itself is drawn on bar i-1."""
    n = len(c)
    L = swing_len
    obs = []
    sh_p = sh_i = sl_p = sl_i = None
    last_bull_rt = last_bear_rt = None
    prev_bear_now = prev_bull_now = False
    prev_sl_i = prev_sh_i = None
    ev = np.zeros(n, dtype=int)
    last = np.zeros(n, dtype=int)
    last_dir = 0
    first_ob_bar = n - 1 - hist_bars  # zones are only created after this bar (like the indicator)

    for i in range(n):
        if i >= 2 * L:
            ctr = i - L
            if h[ctr] == h[ctr - L:i + 1].max():
                sh_p, sh_i = h[ctr], ctr
            if l[ctr] == l[ctr - L:i + 1].min():
                sl_p, sl_i = l[ctr], ctr

        bear_now = (sl_p is not None and i > sl_i and i >= 1
                    and c[i] < sl_p and c[i - 1] >= sl_p)
        bull_now = (sh_p is not None and i > sh_i and i >= 1
                    and c[i] > sh_p and c[i - 1] <= sh_p)

        to_i = i - 1
        got_bull = got_bear = False
        logged = []
        in_range = i > first_ob_bar

        if prev_bear_now:
            if prev_sl_i is not None and in_range:
                z = make_zone(h, l, prev_sl_i, to_i, False)
                if z and not overlaps_active(obs, z[0], z[1]):
                    obs.insert(0, dict(top=z[0], bottom=z[1], bull=False,
                                       active=True, created=to_i))
                    prune(obs)
            sl_p = sl_i = None

        if prev_bull_now:
            if prev_sh_i is not None and in_range:
                z = make_zone(h, l, prev_sh_i, to_i, True)
                if z and not overlaps_active(obs, z[0], z[1]):
                    obs.insert(0, dict(top=z[0], bottom=z[1], bull=True,
                                       active=True, created=to_i))
                    prune(obs)
            sh_p = sh_i = None

        for ob in obs:
            if not ob["active"]:
                continue
            # invalidation
            if ob["bull"]:
                if inv == "Wick":
                    invalid = l[i] < ob["bottom"]
                else:
                    invalid = i > 0 and c[i - 1] < ob["bottom"]
            else:
                if inv == "Wick":
                    invalid = h[i] > ob["top"]
                else:
                    invalid = i > 0 and c[i - 1] > ob["top"]
            if invalid:
                ob["active"] = False
            # retest of previous candle (checked even on the bar that invalidates, like the indicator)
            if i > 0:
                p = i - 1
                if ob["bull"]:
                    rt = (o[p] > ob["top"] and c[p] > ob["top"]
                          and ob["bottom"] <= l[p] <= ob["top"])
                else:
                    rt = (o[p] < ob["bottom"] and c[p] < ob["bottom"]
                          and ob["bottom"] <= h[p] <= ob["top"])
                if rt and p > ob["created"]:
                    last_side = last_bull_rt if ob["bull"] else last_bear_rt
                    if last_side is None or p - last_side >= RETEST_GAP:
                        logged.append(ob)
                        if ob["bull"]:
                            last_bull_rt = p
                        else:
                            last_bear_rt = p

        # keep only arrows the indicator would draw: the zone must still be active
        # and among the nearest zones to the current price
        if logged:
            if only_visible:
                show = set()
                for j in nearest_active(obs, True, c[i], nearest) | nearest_active(obs, False, c[i], nearest):
                    show.add(id(obs[j]))
                logged = [ob for ob in logged if id(ob) in show]
            for ob in logged:
                if ob["bull"]:
                    got_bull = True
                else:
                    got_bear = True

        if got_bull and not got_bear:
            ev[i] = 1
        elif got_bear and not got_bull:
            ev[i] = -1
        if ev[i] != 0:
            last_dir = int(ev[i])
        last[i] = last_dir

        prev_bear_now, prev_bull_now = bear_now, bull_now
        prev_sl_i, prev_sh_i = sl_i, sh_i

    return ev, last


# ----------------------------- DATA ----------------------------------------
def load(sym, interval, period):
    import yfinance as yf
    df = yf.Ticker(sym).history(period=period, interval=interval, auto_adjust=False)
    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    return df


def build_daily(sym):
    """Daily candles with a 17:00 New York cut-off, built from 1-hour data."""
    uses_ny17 = DAILY_MODE == "ny17" or (
        DAILY_MODE == "auto" and (sym.endswith("=X") or sym.endswith("=F")))
    if not uses_ny17:
        return load(sym, "1d", "3y")
    h1 = load(sym, "1h", "730d")
    if h1.empty:
        return h1
    # wall-clock New York time; shift so the 17:00 cut-off becomes midnight, then group by date
    local = h1.index.tz_convert("America/New_York").tz_localize(None)
    h1 = h1.copy()
    h1.index = local
    key = (h1.index + pd.Timedelta(hours=24 - DAILY_ROLLOVER_HOUR_NY)).floor("D")
    g = h1.groupby(key)
    d = g.agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"})
    d = d[g["Open"].count() >= 3]  # ignore stray 1-2 hour fragments around the weekend
    return d.dropna(subset=["Open", "High", "Low", "Close"])


def analyze(sym, dry=False):
    daily = build_daily(sym) if USE_DAILY_FILTER else None
    m15 = load(sym, TIMEFRAME, TF_PERIOD)

    def too_little(d, m):
        return len(m) < 50 or (d is not None and len(d) < 50)

    if too_little(daily, m15) and sym in FALLBACKS:
        print(f"[{sym}] no usable data, trying {FALLBACKS[sym]}")
        alt = FALLBACKS[sym]
        daily = build_daily(alt) if USE_DAILY_FILTER else None
        m15 = load(alt, TIMEFRAME, TF_PERIOD)
        sym = alt
    if too_little(daily, m15):
        print(f"[{sym}] not enough data (daily={None if daily is None else len(daily)}, {TIMEFRAME}={len(m15)})")
        STATUS.append(f"{pretty(sym)}: NO DATA from Yahoo right now")
        return []

    # keep only completed 15m candles
    now = pd.Timestamp.now(tz=m15.index.tz)
    done = m15[m15.index + pd.Timedelta(minutes=TF_MIN) <= now]
    forming = m15[m15.index + pd.Timedelta(minutes=TF_MIN) > now]
    m15 = done
    # TradingView confirms an arrow the moment the NEXT candle opens (the first tick of it).
    # To be as early as TradingView, add the newly opened candle with only its opening price.
    if len(forming) and len(done):
        op = float(forming["Open"].iloc[-1])
        m15 = pd.concat([done, pd.DataFrame(
            {"Open": [op], "High": [op], "Low": [op], "Close": [op]}, index=[forming.index[-1]])])

    arr = lambda d, k: d[k].to_numpy(dtype=float)
    daily_dir = 0
    if USE_DAILY_FILTER:
        _, d_last = run_engine(arr(daily, "Open"), arr(daily, "High"), arr(daily, "Low"), arr(daily, "Close"))
        daily_dir = int(d_last[-1])

    ev, _ = run_engine(arr(m15, "Open"), arr(m15, "High"), arr(m15, "Low"), arr(m15, "Close"))

    # streak of same-direction arrows (an opposite arrow resets it)
    n = len(ev)
    streak, prev, idxs = 0, 0, []
    hits = []
    for i in range(n):
        if ev[i] == 0:
            continue
        if ev[i] == prev:
            streak += 1
            idxs.append(i)
        else:
            streak, idxs = 1, [i]
        prev = int(ev[i])
        if i >= n - LOOKBACK_BARS and streak >= ARROWS_IN_ROW:
            if (not USE_DAILY_FILTER) or daily_dir == ev[i]:
                hits.append((i, int(ev[i]), streak, list(idxs)))

    def fmt(ts):  # show times in Indian time
        return ts.tz_convert("Asia/Kolkata").strftime("%d %b %H:%M")

    name = {1: "UP", -1: "DOWN", 0: "NONE"}
    recent = [(str(m15.index[i - 1])[:16], name[int(ev[i])]) for i in range(n) if ev[i] != 0][-5:]
    daily_note = f"daily last arrow: {name[daily_dir]} | " if USE_DAILY_FILTER else "daily filter OFF | "
    print(f"[{sym}] {daily_note}last {TIMEFRAME} arrows: {recent}")

    # readable status line (Indian time) for the test/status email
    ev_idx = [i for i in range(n) if ev[i] != 0]
    shown = ", ".join(f"{fmt(m15.index[i - 1])} {name[int(ev[i])]}" for i in ev_idx[-4:]) or "none found"
    run_txt = f"{streak} {name[prev]} in a row" if streak else "no arrows"
    daily_txt = f"daily {name[daily_dir]} | " if USE_DAILY_FILTER else ""
    STATUS.append(f"{pretty(sym)}: {daily_txt}last arrows (IST): {shown} | current run: {run_txt} | "
                  f"alert now: {'YES' if hits else 'no'}")

    alerts = []
    for i, d, s, idxs in hits:
        times = ", ".join(fmt(m15.index[j - 1]) for j in idxs[-6:])
        alerts.append(dict(
            key=f"{sym}|{m15.index[i]}|{d}",
            name=pretty(sym),
            dir_txt="UP" if d == 1 else "DOWN",
            body=(f"{pretty(sym)}  ({sym})\n"
                  f"  Signal: {s} {name[d]} arrows in a row on {TIMEFRAME}\n"
                  + (f"  Daily last arrow: {name[daily_dir]}\n" if USE_DAILY_FILTER else "") +
                  f"  Arrow candle times (IST): {times}\n"
                  f"  Price: {m15['Close'].iloc[i]:.5g}\n")))
    return alerts


# ----------------------------- EMAIL ---------------------------------------
def send_email(subject, body):
    user = os.environ.get("GMAIL_USER")
    pwd = os.environ.get("GMAIL_APP_PASSWORD")
    if not user or not pwd:
        sys.exit("Set GMAIL_USER and GMAIL_APP_PASSWORD (Gmail app password).")
    to = os.environ.get("EMAIL_TO", user)
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = user
    msg["To"] = to
    msg.set_content(body)
    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as s:
        s.login(user, pwd.replace(" ", ""))
        s.send_message(msg)


def send_push(title, message):
    """Phone notification with sound through the free ntfy app (optional).
    Needs the NTFY_TOPIC secret. If it is not set, nothing happens."""
    topic = os.environ.get("NTFY_TOPIC", "").strip()
    if not topic:
        return
    try:
        req = urllib.request.Request(
            f"https://ntfy.sh/{topic}",
            data=message[:3500].encode("utf-8"),
            headers={"Title": title.encode("ascii", "ignore").decode(), "Priority": "high",
                     "Tags": "chart_with_upwards_trend"},
            method="POST")
        urllib.request.urlopen(req, timeout=20).read()
        print("Phone notification sent.")
    except Exception as e:
        print(f"Phone notification failed: {e}")


def run_symbols(symbols, dry):
    """Check all symbols (several at the same time if WORKERS > 1). Returns [(symbol, alerts, error)]."""
    def work(sym):
        try:
            return sym, analyze(sym, dry), None
        except Exception as e:
            return sym, [], e

    if WORKERS <= 1:
        out = []
        for sym in symbols:
            time.sleep(1)  # be gentle with Yahoo
            out.append(work(sym))
        return out
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        return list(ex.map(work, symbols))


def load_symbols():
    try:
        with open(SYMBOLS_FILE, encoding="utf-8-sig") as f:
            syms = [ln.split("#")[0].strip() for ln in f]
        syms = [x for x in syms if x]
        if syms:
            return syms
    except FileNotFoundError:
        pass
    return SYMBOLS


def load_state():
    try:
        with open(STATE_FILE) as f:
            return json.load(f)
    except Exception:
        return {"sent": []}


def save_state(state):
    state["sent"] = state["sent"][-300:]
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true", help="print only, no email")
    ap.add_argument("--test", action="store_true", help="send a test email")
    a = ap.parse_args()

    if a.test:
        # Test email + a status report of what the scanner sees right now for every symbol.
        for sym, _alerts, err in run_symbols(load_symbols(), True):
            if err:
                STATUS.append(f"{pretty(sym)}: ERROR {err}")
        STATUS.sort()
        now_ist = pd.Timestamp.now(tz="Asia/Kolkata").strftime("%d %b %Y %H:%M")
        head = (f"Scanner test OK. Status at {now_ist} IST\n"
                f"Settings: arrows in a row = {ARROWS_IN_ROW}, daily filter = {'ON' if USE_DAILY_FILTER else 'OFF'}, "
                f"list = {SYMBOLS_FILE}\n"
                "Arrow times are the candle where the arrow is drawn (Indian time).\n\n")
        send_email("Arrow scanner test", head + "\n".join(STATUS))
        send_push("Arrow scanner test", "Your phone notification works.")
        print("Test email sent.")
        return

    state = load_state()
    new_alerts = []
    for sym, alerts, err in run_symbols(load_symbols(), a.dry):
        if err:
            print(f"[{sym}] error: {err}")
            continue
        for al in alerts:
            if al["key"] not in state["sent"]:
                new_alerts.append(al)

    if new_alerts:
        names = ", ".join(f"{x['name']} {x['dir_txt']}" for x in new_alerts)
        subject = f"{ALERT_PREFIX}: {names}"
        body = "\n".join(x["body"] for x in new_alerts)
        print(f"ALERT -> {subject}")
        if not a.dry:
            send_email(subject, body)
            send_push(subject, body)
            state["sent"] += [x["key"] for x in new_alerts]
    else:
        print("No new alerts this run.")
    if not a.dry:
        save_state(state)


if __name__ == "__main__":
    main()
