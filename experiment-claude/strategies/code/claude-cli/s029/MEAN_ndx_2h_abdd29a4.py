import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (5, 30, "int"),        # ventana para media de precio y ATR
    "c_min": (2, 8, "int"),     # minimo de barras rojas consecutivas para entrar
    "r_min": (0.5, 4.0, "float"),   # desviacion minima (en ATRs) bajo la media para entrar
    "r_out": (0.0, 2.0, "float"),   # desviacion maxima (en ATRs) bajo la media para permitir salida
    "hold_max": (3, 40, "int"), # maximo de barras en posicion antes de forzar salida
}


def _consecutive_red_count(is_red: pd.Series) -> pd.Series:
    """Cuenta barras rojas consecutivas terminando en la barra actual.
    Solo usa informacion pasada y presente (cumsum/cumcount son causales)."""
    group_id = (~is_red).cumsum()
    counts = is_red.groupby(group_id).cumcount() + 1
    counts = counts.where(is_red, 0)
    return counts.astype(float)


def indicators(df, n, c_min, r_min, r_out, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    close_prev = close.shift(1)

    is_red = close < close_prev
    c = _consecutive_red_count(is_red.fillna(False))

    media = close.rolling(n).mean()

    tr = pd.concat(
        [
            (high - low),
            (high - close_prev).abs(),
            (low - close_prev).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n).mean()
    atr_safe = atr.replace(0.0, np.nan)

    r = (close - media) / atr_safe

    out = pd.DataFrame(index=df.index)
    out["close_prev"] = close_prev
    out["is_red"] = is_red
    out["c"] = c
    out["media"] = media
    out["atr"] = atr
    out["r"] = r
    return out


def generate_signals(df, n, c_min, r_min, r_out, hold_max):
    ind = indicators(df, n, c_min, r_min, r_out, hold_max)

    close = df["close"]
    close_prev = ind["close_prev"]
    c = ind["c"]
    r = ind["r"]

    raw_entry = (c >= c_min) & (r <= -r_min)
    raw_exit = (close > close_prev) & (r >= -r_out)

    raw_entry = raw_entry.fillna(False).to_numpy()
    raw_exit = raw_exit.fillna(False).to_numpy()

    n_bars = len(df)
    entries = np.zeros(n_bars, dtype=bool)
    exits = np.zeros(n_bars, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n_bars):
        if in_position:
            bars_held += 1
            if raw_exit[i] or bars_held >= hold_max:
                exits[i] = True
                in_position = False
                bars_held = 0
        else:
            if raw_entry[i]:
                entries[i] = True
                in_position = True
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits