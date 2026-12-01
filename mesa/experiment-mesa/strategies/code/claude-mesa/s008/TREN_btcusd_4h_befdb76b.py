import pandas as pd
import numpy as np

PARAM_SPACE = {
    "w": (60, 120, "int"),
    "conc_mult": (1.6, 2.8, "float"),
    "hold_max": (6, 18, "int"),
}


def _window_poc_conc(df, w, nb=10):
    """Para cada barra i, calcula poc, conc, lo y hi usando la ventana de w barras
    que termina en i (incluyendo i), sin usar información futura."""
    high = df["high"].values
    low = df["low"].values
    close = df["close"].values
    volume = df["volume"].values
    n = len(df)
    typical = (high + low + close) / 3.0

    poc = np.full(n, np.nan)
    conc = np.full(n, np.nan)
    lo_arr = np.full(n, np.nan)
    hi_arr = np.full(n, np.nan)

    for i in range(n):
        start = i - w + 1
        if start < 0:
            continue
        lo = low[start:i + 1].min()
        hi = high[start:i + 1].max()
        rng = hi - lo
        if rng <= 0:
            lo_arr[i] = lo
            hi_arr[i] = hi
            continue

        tp = typical[start:i + 1]
        vol = volume[start:i + 1]

        bin_width = rng / nb
        # Índice de cubeta para cada barra de la ventana (0..nb-1), acotado por si tp==hi
        idx = np.floor((tp - lo) / bin_width).astype(int)
        idx = np.clip(idx, 0, nb - 1)

        bucket_vol = np.zeros(nb)
        for b in range(nb):
            mask = idx == b
            if mask.any():
                bucket_vol[b] = vol[mask].sum()

        total_vol = bucket_vol.sum()
        if total_vol <= 0:
            lo_arr[i] = lo
            hi_arr[i] = hi
            continue

        modal_bin = int(np.argmax(bucket_vol))
        poc_val = lo + (modal_bin + 0.5) * bin_width
        conc_val = bucket_vol[modal_bin] / total_vol

        poc[i] = poc_val
        conc[i] = conc_val
        lo_arr[i] = lo
        hi_arr[i] = hi

    return poc, conc, lo_arr, hi_arr


def indicators(df, w, conc_mult, hold_max):
    poc, conc, lo_arr, hi_arr = _window_poc_conc(df, w, nb=10)

    rng = hi_arr - lo_arr

    out = pd.DataFrame(index=df.index)
    out["poc"] = poc
    out["conc"] = conc
    out["conc_score"] = conc * 10.0
    out["lo"] = lo_arr
    out["hi"] = hi_arr
    out["range"] = rng
    out["close"] = df["close"]
    out["target_level"] = df["close"] + 0.25 * rng
    out["stop_level"] = poc - 0.10 * rng
    return out


def generate_signals(df, w, conc_mult, hold_max):
    n = len(df)
    poc, conc, lo_arr, hi_arr = _window_poc_conc(df, w, nb=10)
    rng = hi_arr - lo_arr
    close = df["close"].values

    not_midnight = df.index.hour != 0

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_close = np.nan
    entry_lo = np.nan
    entry_hi = np.nan
    entry_poc = np.nan

    for i in range(n):
        if i == 0:
            continue

        if in_position:
            bars_held = i - entry_idx
            entry_rng = entry_hi - entry_lo
            target_level = entry_close + 0.25 * entry_rng
            stop_level = entry_poc - 0.10 * entry_rng

            hit_target = close[i] >= target_level
            hit_stop = close[i] <= stop_level
            hit_time = bars_held >= hold_max

            if (hit_target or hit_stop or hit_time) and not_midnight[i]:
                exits[i] = True
                in_position = False
                entry_idx = -1
            continue

        # Buscar entrada solo si no hay posición abierta
        if not not_midnight[i]:
            continue

        p = poc[i]
        c = conc[i]
        r = rng[i]
        if np.isnan(p) or np.isnan(c) or np.isnan(r) or r <= 0:
            continue

        cross_up = close[i] > p and close[i - 1] <= p
        conc_ok = (c * 10.0) >= conc_mult

        if cross_up and conc_ok:
            entries[i] = True
            in_position = True
            entry_idx = i
            entry_close = close[i]
            entry_lo = lo_arr[i]
            entry_hi = hi_arr[i]
            entry_poc = p

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s