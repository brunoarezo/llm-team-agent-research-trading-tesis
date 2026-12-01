import pandas as pd
import numpy as np

PARAM_SPACE = {
    "pos_thr": (0.4, 0.9, "float"),          # posicion minima del cierre en el rango de la 1a barra
    "rng_mult": (0.8, 2.5, "float"),         # multiplo del rango medio historico de 1as barras
    "vol_mult": (0.8, 2.5, "float"),         # multiplo del volumen medio historico de 1as barras
    "hold_bars": (2, 12, "int"),             # barras maximas en la posicion
    "lookback_sessions": (10, 40, "int"),    # nº de sesiones previas para las medias de referencia
}

# Nº aproximado de barras de 30min que dura la sesion europea de contado
# (constante fija de calendario, no se deriva de los datos -> no introduce
# informacion futura).
SESSION_MAX_BARS = 17


def indicators(df, pos_thr, rng_mult, vol_mult, hold_bars, lookback_sessions):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    bar_range = high - low
    safe_range = bar_range.replace(0, np.nan)
    pos_in_range = (close - low) / safe_range

    # Fecha de sesion derivada unicamente del propio timestamp de la barra
    # (no requiere ver barras futuras).
    session_date = df.index.normalize()
    is_first_bar = (session_date.to_series(index=df.index).groupby(session_date).cumcount() == 0)

    # Serie reducida a solo las primeras barras de cada sesion, en orden
    # cronologico. shift(1) se aplica sobre ESTA serie reducida, de modo que
    # el valor usado en la sesion k solo depende de las sesiones k-1, k-2, ...
    # (estrictamente pasadas), nunca de la sesion actual ni de sesiones
    # futuras.
    fb_range = bar_range[is_first_bar]
    fb_vol = volume[is_first_bar]

    avg_range_prev_fb = fb_range.shift(1).rolling(lookback_sessions, min_periods=lookback_sessions).mean()
    avg_vol_prev_fb = fb_vol.shift(1).rolling(lookback_sessions, min_periods=lookback_sessions).mean()

    avg_range_prev = pd.Series(np.nan, index=df.index)
    avg_vol_prev = pd.Series(np.nan, index=df.index)
    avg_range_prev.loc[fb_range.index] = avg_range_prev_fb.values
    avg_vol_prev.loc[fb_vol.index] = avg_vol_prev_fb.values

    out = pd.DataFrame(index=df.index)
    out["pos_in_range"] = pos_in_range
    out["bar_range"] = bar_range
    out["avg_range_prev"] = avg_range_prev
    out["avg_vol_prev"] = avg_vol_prev
    out["is_first_bar"] = is_first_bar.astype(int)
    return out


def generate_signals(df, pos_thr, rng_mult, vol_mult, hold_bars, lookback_sessions):
    ind = indicators(df, pos_thr, rng_mult, vol_mult, hold_bars, lookback_sessions)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_first_bar = ind["is_first_bar"].astype(bool)
    entry_raw = (
        is_first_bar
        & (ind["pos_in_range"] > pos_thr)
        & (ind["bar_range"] > rng_mult * ind["avg_range_prev"])
        & (df["volume"] > vol_mult * ind["avg_vol_prev"])
    ).fillna(False)

    close = df["close"].values
    low = df["low"].values
    entry_raw_vals = entry_raw.values
    n = len(df)

    in_position = False
    low_B = None
    bars_held = 0

    session_cap = max(int(hold_bars), 1)
    max_hold_effective = min(session_cap, SESSION_MAX_BARS - 1) if SESSION_MAX_BARS > 1 else session_cap

    i = 0
    while i < n:
        if not in_position:
            if entry_raw_vals[i]:
                entries.iloc[i] = True
                in_position = True
                low_B = low[i]
                bars_held = 0
        else:
            bars_held += 1
            cond_stop = close[i] < low_B
            cond_time = bars_held >= max_hold_effective
            cond_last_bar = i == n - 1
            if cond_stop or cond_time or cond_last_bar:
                exits.iloc[i] = True
                in_position = False
                low_B = None
                bars_held = 0
        i += 1

    return entries, exits