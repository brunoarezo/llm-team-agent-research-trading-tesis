import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "pct_comp": (10.0, 50.0, "float"),
    "ruptura_n": (5, 40, "int"),
    "vol_mult": (0.8, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, atr_n, pct_comp, ruptura_n, vol_mult, hold_max):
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

    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    # ATR de la barra anterior (dato ya cerrado) para evitar cualquier fuga.
    atr_prev = atr.shift(1)

    # Percentil de compresion calculado sobre la propia distribucion historica
    # del ATR (auto-escalado), usando solo datos hasta la barra anterior.
    comp_threshold = atr_prev.rolling(200, min_periods=50).quantile(pct_comp / 100.0)
    comprimido = (atr_prev <= comp_threshold).astype(float)

    # Nivel de ruptura: maximo de las 'ruptura_n' barras previas (excluye la actual).
    breakout_level = high.shift(1).rolling(ruptura_n, min_periods=ruptura_n).max()

    # Volumen medio de referencia calculado con datos previos a la barra de ruptura.
    avg_volume = volume.shift(1).rolling(50, min_periods=50).mean()
    vol_ratio = volume / avg_volume

    # Media movil de cierre usada como criterio de salida por reversion.
    close_mean = close.rolling(ruptura_n, min_periods=ruptura_n).mean()

    out = pd.DataFrame(
        {
            "atr": atr,
            "atr_prev": atr_prev,
            "comp_threshold": comp_threshold,
            "comprimido": comprimido,
            "breakout_level": breakout_level,
            "avg_volume": avg_volume,
            "vol_ratio": vol_ratio,
            "close_mean": close_mean,
            "hold_max_param": float(hold_max),
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, pct_comp, ruptura_n, vol_mult, hold_max):
    ind = indicators(df, atr_n, pct_comp, ruptura_n, vol_mult, hold_max)

    comprimido = ind["comprimido"] > 0.5
    breakout = df["close"] > ind["breakout_level"]
    vol_ok = df["volume"] >= (vol_mult * ind["avg_volume"])

    raw_entry = (
        comprimido
        & breakout
        & vol_ok
        & ind["breakout_level"].notna()
        & ind["comp_threshold"].notna()
        & ind["avg_volume"].notna()
    )

    exit_price_cond = df["close"] < ind["close_mean"]
    exit_price_cond = exit_price_cond & ind["close_mean"].notna()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    raw_entry_vals = raw_entry.to_numpy()
    exit_cond_vals = exit_price_cond.to_numpy()

    in_position = False
    bars_in_pos = 0
    hold_max_int = int(hold_max)

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            if exit_cond_vals[i] or bars_in_pos >= hold_max_int:
                exits[i] = True
                in_position = False
                bars_in_pos = 0
        else:
            if raw_entry_vals[i]:
                entries[i] = True
                in_position = True
                bars_in_pos = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits