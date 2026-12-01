import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 60, "int"),
    "band_k": (1.0, 3.5, "float"),
    "vol_mult": (1.2, 3.0, "float"),
    "hold_max": (5, 40, "int"),
    "stop_atr": (1.0, 4.0, "float"),
}


def indicators(df, ma_n, band_k, vol_mult, hold_max, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ma = close.rolling(ma_n, min_periods=ma_n).mean()
    sd = close.rolling(ma_n, min_periods=ma_n).std()
    ma_ref = ma.shift(ma_n)
    act = volume.rolling(50, min_periods=50).mean()

    band_lower = ma - band_k * sd
    rng = (high - low).replace(0, np.nan)
    close_pos = (close - low) / rng
    upper_close = close > (high - 0.35 * (high - low))

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14, min_periods=14).mean()

    fondo_intacto = ma > ma_ref
    dislocacion = close < band_lower
    ejecucion_forzada = volume > vol_mult * act

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["sd"] = sd
    out["ma_ref"] = ma_ref
    out["act"] = act
    out["band_lower"] = band_lower
    out["close_pos_in_range"] = close_pos
    out["atr"] = atr
    out["fondo_intacto"] = fondo_intacto.astype(float)
    out["dislocacion"] = dislocacion.astype(float)
    out["ejecucion_forzada"] = ejecucion_forzada.astype(float)
    out["upper_close"] = upper_close.astype(float)

    return out


def generate_signals(df, ma_n, band_k, vol_mult, hold_max, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ind = indicators(df, ma_n, band_k, vol_mult, hold_max, stop_atr)

    ma = ind["ma"]
    ma_ref = ind["ma_ref"]
    band_lower = ind["band_lower"]
    act = ind["act"]
    atr = ind["atr"]

    valid = ma.notna() & ma_ref.notna() & band_lower.notna() & act.notna() & atr.notna()

    fondo_intacto = ma > ma_ref
    dislocacion = close < band_lower
    ejecucion_forzada = df["volume"] > vol_mult * act
    agotamiento_vendedor = close > (high - 0.35 * (high - low))

    entries = valid & fondo_intacto & dislocacion & ejecucion_forzada & agotamiento_vendedor
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0
    entry_close = np.nan
    entry_atr = np.nan

    close_vals = close.values
    ma_vals = ma.values
    atr_vals = atr.values
    entries_vals = entries.values

    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            stop_level = entry_close - stop_atr * entry_atr
            crossed_ma = (not np.isnan(ma_vals[i])) and (close_vals[i] > ma_vals[i])
            hit_stop = (not np.isnan(stop_level)) and (close_vals[i] < stop_level)
            time_out = bars_in_pos >= hold_max

            if crossed_ma or hit_stop or time_out:
                exits_arr[i] = True
                in_position = False
                bars_in_pos = 0
                entry_close = np.nan
                entry_atr = np.nan
                continue

        if (not in_position) and entries_vals[i]:
            in_position = True
            bars_in_pos = 0
            entry_close = close_vals[i]
            entry_atr = atr_vals[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits