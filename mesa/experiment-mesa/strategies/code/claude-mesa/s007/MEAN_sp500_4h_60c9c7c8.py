import pandas as pd
import numpy as np

PARAM_SPACE = {
    "loc_c": (0.15, 0.65, "float"),
    "stop_atr": (2.0, 6.0, "float"),
    "n_ref": (10, 40, "int"),
}

ALLOWED_HOURS = {4, 8, 12, 16, 20}
BAND_HALF = 0.18
MAG_THRESHOLD = -0.0040
PART_THRESHOLD = 1.30
ATR_PERIOD = 14


def _true_range(df):
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    a = high - low
    b = (high - prev_close).abs()
    c = (low - prev_close).abs()
    return pd.concat([a, b, c], axis=1).max(axis=1)


def indicators(df, loc_c, stop_atr, n_ref):
    idx = df.index
    n = len(df)

    hour_arr = idx.hour.values
    date_arr = idx.normalize().values

    close = df["close"].values
    high = df["high"].values
    low = df["low"].values
    volume = df["volume"].values

    c12 = np.full(n, np.nan)
    pc = np.full(n, np.nan)
    hiN = np.full(n, np.nan)
    loN = np.full(n, np.nan)
    loc = np.full(n, np.nan)
    magnitude = np.full(n, np.nan)
    vol12 = np.full(n, np.nan)
    participation = np.full(n, np.nan)

    cur_date = None
    cur_hi = -np.inf
    cur_lo = np.inf

    last_20_close = np.nan
    last_20_date = None

    vol12_history = []  # volumes of previous 12:00 bars, in order, strictly before current

    n_ref_i = int(n_ref)

    for i in range(n):
        d = date_arr[i]
        h = hour_arr[i]

        if d != cur_date:
            cur_date = d
            cur_hi = -np.inf
            cur_lo = np.inf

        # accumulate hi/lo using ONLY bars at hours 04, 08, 12 (never 00:00)
        if h in (4, 8, 12):
            if high[i] > cur_hi:
                cur_hi = high[i]
            if low[i] < cur_lo:
                cur_lo = low[i]

        if h == 12:
            c12[i] = close[i]
            vol12[i] = volume[i]

            # pc = close of 20:00 bar of the previous business date (strictly earlier)
            if last_20_date is not None and last_20_date < d:
                pc[i] = last_20_close

            if np.isfinite(cur_hi) and np.isfinite(cur_lo) and cur_hi > cur_lo:
                hiN[i] = cur_hi
                loN[i] = cur_lo
                loc[i] = (c12[i] - cur_lo) / (cur_hi - cur_lo)

            if np.isfinite(pc[i]) and pc[i] != 0:
                magnitude[i] = c12[i] / pc[i] - 1.0

            if n_ref_i > 0 and len(vol12_history) >= n_ref_i:
                hist = vol12_history[-n_ref_i:]
                med = np.median(hist)
                if med > 0:
                    participation[i] = vol12[i] / med

            vol12_history.append(vol12[i])

        if h == 20:
            last_20_close = close[i]
            last_20_date = d

    out = pd.DataFrame(
        {
            "c12": c12,
            "pc": pc,
            "hiN": hiN,
            "loN": loN,
            "loc": loc,
            "magnitude": magnitude,
            "vol12": vol12,
            "participation": participation,
        },
        index=idx,
    )

    tr = _true_range(df)
    out["atr"] = tr.rolling(ATR_PERIOD, min_periods=ATR_PERIOD).mean()

    # expose band bounds used by the selection (depend on loc_c) for inspection
    out["band_low"] = loc_c - BAND_HALF
    out["band_high"] = loc_c + BAND_HALF
    out["stop_atr_mult"] = stop_atr

    return out


def generate_signals(df, loc_c, stop_atr, n_ref):
    ind = indicators(df, loc_c, stop_atr, n_ref)
    idx = df.index
    n = len(df)

    hour_arr = idx.hour.values
    date_arr = idx.normalize().values
    open_ = df["open"].values
    low = df["low"].values

    atr = ind["atr"].values

    cond_mag = (ind["magnitude"] <= MAG_THRESHOLD).values
    cond_loc = ((ind["loc"] >= (loc_c - BAND_HALF)) & (ind["loc"] <= (loc_c + BAND_HALF))).values
    cond_part = (ind["participation"] <= PART_THRESHOLD).values
    signal_vals = cond_mag & cond_loc & cond_part

    # map: date -> index of its 20:00 bar (if present)
    date_to_20idx = {}
    for j in range(n):
        if hour_arr[j] == 20:
            date_to_20idx[date_arr[j]] = j

    unique_dates = np.array(sorted(pd.unique(date_arr)))
    date_to_pos = {d: p for p, d in enumerate(unique_dates)}

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    stop_level = np.nan
    vencimiento_idx = -1

    for i in range(n):
        h = hour_arr[i]
        d = date_arr[i]

        if in_position:
            if h in ALLOWED_HOURS:
                if low[i] <= stop_level:
                    exits_arr[i] = True
                    in_position = False
                    continue
                if i == vencimiento_idx:
                    exits_arr[i] = True
                    in_position = False
                    continue
            # not an evaluable hour (00:00) -> do nothing, wait for next allowed bar
            continue

        # not in position: check for a fresh entry at a 16:00 bar whose
        # preceding 12:00 bar (same date) fired the signal
        if h == 16 and i > 0:
            prev = i - 1
            if hour_arr[prev] == 12 and date_arr[prev] == d and signal_vals[prev]:
                atr_prev = atr[prev]
                if np.isfinite(atr_prev):
                    pos_d = date_to_pos.get(d, None)
                    if pos_d is not None and pos_d + 3 < len(unique_dates):
                        venc_date = unique_dates[pos_d + 3]
                        venc_idx = date_to_20idx.get(venc_date, None)
                        if venc_idx is not None and venc_idx > i:
                            entry_open = open_[i]
                            stop_level = entry_open - stop_atr * atr_prev
                            vencimiento_idx = venc_idx
                            entries_arr[i] = True
                            in_position = True

    entries = pd.Series(entries_arr, index=idx)
    exits = pd.Series(exits_arr, index=idx)

    return entries, exits