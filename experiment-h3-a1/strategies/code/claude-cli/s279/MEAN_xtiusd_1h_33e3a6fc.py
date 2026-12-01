import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_look": (5, 30, "int"),
    "vol_mult": (1.0, 3.0, "float"),
    "tp_atr": (0.5, 5.0, "float"),
    "hold_bars": (5, 60, "int"),
}


def indicators(df, n_look, vol_mult, tp_atr, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_look, min_periods=n_look).mean()

    # minimo y volumen medio de las n_look barras PREVIAS a la barra actual,
    # excluyendo la barra actual (shift(1) antes del rolling).
    min_n = low.shift(1).rolling(n_look, min_periods=n_look).min()
    vol_avg = volume.shift(1).rolling(n_look, min_periods=n_look).mean()
    vol_ratio = volume / vol_avg

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["min_n"] = min_n
    out["vol_avg"] = vol_avg
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df, n_look, vol_mult, tp_atr, hold_bars):
    ind = indicators(df, n_look, vol_mult, tp_atr, hold_bars)
    min_n = ind["min_n"]
    atr = ind["atr"]
    vol_avg = ind["vol_avg"]

    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # Barra b ya cerrada: barrio el minimo previo (a) y recompro dentro de la
    # propia barra, cerrando por encima de ese minimo (b), con volumen de tics
    # muy por encima de lo habitual (c) -> huella de ejecucion forzada.
    cond_sweep = low < min_n
    cond_reject = close > min_n
    cond_vol = volume > (vol_mult * vol_avg)

    entries = (cond_sweep & cond_reject & cond_vol).fillna(False)

    # Identificador de "trade" causal: cuenta cuantas entradas ha habido hasta
    # (e incluyendo) la barra actual. Todo lo que sigue solo usa informacion
    # de la barra actual hacia atras (ffill / cumcount son operaciones causales).
    entry_id = entries.cumsum()
    has_entry = entry_id > 0

    entry_price = close.where(entries).ffill()
    entry_atr = atr.where(entries).ffill()
    entry_min_n = min_n.where(entries).ffill()

    bars_since_entry = df.groupby(entry_id).cumcount()
    bars_since_entry = bars_since_entry.where(has_entry, 0)

    exit_take_profit = close > (entry_price + tp_atr * entry_atr)
    exit_failed_rejection = close < entry_min_n
    exit_time = bars_since_entry >= hold_bars

    exits = has_entry & (exit_take_profit | exit_failed_rejection | exit_time)
    exits = exits.fillna(False)

    return entries.astype(bool), exits.astype(bool)