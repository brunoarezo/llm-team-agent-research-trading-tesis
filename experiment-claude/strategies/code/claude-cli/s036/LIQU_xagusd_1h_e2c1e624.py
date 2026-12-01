import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (10, 60, "int"),
    "percentil": (85.0, 99.0, "float"),
    "v": (0.5, 3.0, "float"),
    "h": (3, 30, "int"),
}


def indicators(df, n, percentil, v, h):
    close = df["close"]
    volume = df["volume"]

    ret = close.pct_change()
    ret_std = ret.rolling(n, min_periods=n).std()

    vol_thresh = volume.rolling(n, min_periods=n).apply(
        lambda x: np.percentile(x, percentil), raw=True
    )

    is_high_activity = volume > vol_thresh
    is_bearish_extreme = ret < (-v * ret_std)
    is_climax = (is_high_activity & is_bearish_extreme).astype(float)

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["ret_std"] = ret_std
    out["vol_thresh"] = vol_thresh
    out["is_climax"] = is_climax
    out["climax_high"] = df["high"].where(is_climax.astype(bool))
    out["climax_low"] = df["low"].where(is_climax.astype(bool))
    out["climax_close"] = close.where(is_climax.astype(bool))

    return out


def generate_signals(df, n, percentil, v, h):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ind = indicators(df, n, percentil, v, h)
    is_climax = ind["is_climax"].astype(bool)

    # La barra de clímax es la anterior (t-1); en la barra actual (t)
    # exigimos confirmación: cierre por encima del cierre de la barra de clímax.
    climax_prev = is_climax.shift(1).fillna(False)
    climax_close_prev = ind["climax_close"].shift(1)
    climax_high_prev = ind["climax_high"].shift(1)
    climax_low_prev = ind["climax_low"].shift(1)

    confirm = close > climax_close_prev
    entries = (climax_prev & confirm).fillna(False)

    # Para las salidas necesitamos "recordar" el máximo y mínimo de la última
    # barra de clímax que originó una entrada activa, propagándolos hacia
    # adelante sin usar información futura (ffill solo mira hacia atrás).
    ref_high = climax_high_prev.where(entries).ffill()
    ref_low = climax_low_prev.where(entries).ffill()

    # Contador de barras transcurridas desde la última entrada (sin loop
    # explícito): usamos el índice entero y restamos el índice de la última
    # entrada, propagado con ffill.
    idx_pos = pd.Series(np.arange(len(df)), index=df.index)
    entry_idx = idx_pos.where(entries).ffill()
    bars_since_entry = idx_pos - entry_idx

    exit_target = close > ref_high
    exit_stop = close < ref_low
    exit_time = bars_since_entry >= h

    exits = (exit_target | exit_stop | exit_time).fillna(False)
    exits = exits & entry_idx.notna()

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits