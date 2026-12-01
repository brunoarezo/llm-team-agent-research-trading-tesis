import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_len": (5, 30, "int"),
    "pct_thresh": (0.05, 0.35, "float"),
    "range_len": (5, 50, "int"),
    "vol_mult": (1.0, 2.5, "float"),
    "trail_atr": (1.0, 4.5, "float"),
}

_PCTILE_WINDOW = 500


def _atr(df, atr_len):
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_len, min_periods=atr_len).mean()


def _rolling_percentile_rank(series, window):
    # Fraccion de valores del propio historial reciente (incluyendo la barra
    # actual) que quedan por debajo del valor actual. Solo usa datos pasados
    # y presentes dentro de cada ventana, nunca futuros.
    def _rank(x):
        return (x < x[-1]).mean()

    min_p = max(20, window // 5)
    return series.rolling(window, min_periods=min_p).apply(_rank, raw=True)


def indicators(df, atr_len, pct_thresh, range_len, vol_mult, trail_atr):
    atr = _atr(df, atr_len)
    atr_pctile = _rolling_percentile_rank(atr, _PCTILE_WINDOW)
    compression = (atr_pctile <= pct_thresh).astype(float)

    # Maximo de las ultimas range_len barras PREVIAS a la actual (no incluye
    # la barra de ruptura), y volumen medio de las 20 barras previas.
    range_high = df["high"].rolling(range_len, min_periods=range_len).max().shift(1)
    vol_mean = df["volume"].rolling(20, min_periods=20).mean().shift(1)
    vol_ratio = df["volume"] / vol_mean

    breakout_up = (df["close"] > range_high).astype(float)
    vol_confirm = (vol_ratio > vol_mult).astype(float)

    entry_raw = ((compression > 0) & (breakout_up > 0) & (vol_confirm > 0)).astype(float)

    out = pd.DataFrame(
        {
            "atr": atr,
            "atr_pctile": atr_pctile,
            "compression": compression,
            "range_high": range_high,
            "vol_mean": vol_mean,
            "vol_ratio": vol_ratio,
            "entry_raw": entry_raw,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_len, pct_thresh, range_len, vol_mult, trail_atr):
    ind = indicators(df, atr_len, pct_thresh, range_len, vol_mult, trail_atr)

    entry_raw = ind["entry_raw"].fillna(0.0).to_numpy()
    atr_vals = ind["atr"].to_numpy()
    compression_vals = ind["compression"].fillna(0.0).to_numpy()
    range_high_vals = ind["range_high"].to_numpy()
    close_vals = df["close"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    running_max = np.nan
    entry_breakout_level = np.nan

    for i in range(n):
        if not in_position:
            if entry_raw[i] > 0.0 and not np.isnan(atr_vals[i]) and not np.isnan(range_high_vals[i]):
                in_position = True
                entries[i] = True
                running_max = close_vals[i]
                entry_breakout_level = range_high_vals[i]
            continue

        # Ya en posicion: actualizar maximo alcanzado y evaluar salidas.
        if close_vals[i] > running_max:
            running_max = close_vals[i]

        atr_now = atr_vals[i]
        if np.isnan(atr_now):
            continue

        trail_stop_price = running_max - trail_atr * atr_now
        exit_trailing = close_vals[i] <= trail_stop_price

        still_compressed = compression_vals[i] > 0.0
        exit_failed_breakout = (not still_compressed) and (close_vals[i] < entry_breakout_level)

        if exit_trailing or exit_failed_breakout:
            exits[i] = True
            in_position = False
            running_max = np.nan
            entry_breakout_level = np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits