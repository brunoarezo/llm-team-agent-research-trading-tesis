import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "k_rango": (1.0, 3.0, "float"),
    "n_vol": (20, 100, "int"),
    "pct_tics": (0.70, 0.98, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n_atr, k_rango, n_vol, pct_tics, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # ATR calculado con barras previas (excluye la barra actual: shift(1))
    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean().shift(1)

    rango = high - low
    umbral_rango = k_rango * atr

    # Umbral de volumen (percentil) calculado con barras previas
    vol_umbral = (
        volume.rolling(window=n_vol, min_periods=n_vol)
        .quantile(pct_tics)
        .shift(1)
    )

    rango_seguro = rango.replace(0.0, np.nan)
    close_pos = (close - low) / rango_seguro

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["rango"] = rango
    out["umbral_rango"] = umbral_rango
    out["vol_umbral"] = vol_umbral
    out["close_pos"] = close_pos
    out["bajista"] = (close < open_).astype(float)
    return out


def generate_signals(df, n_atr, k_rango, n_vol, pct_tics, hold_max):
    ind = indicators(df, n_atr, k_rango, n_vol, pct_tics, hold_max)

    cond_rango = ind["rango"] > ind["umbral_rango"]
    cond_bajista = df["close"] < df["open"]
    cond_vol = df["volume"] > ind["vol_umbral"]
    cond_recuperacion = ind["close_pos"] > 0.5

    cond = (cond_rango & cond_bajista & cond_vol & cond_recuperacion).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = df["close"].values
    high_vals = df["high"].values
    cond_vals = cond.values

    in_position = False
    pending_entry = False
    entry_high = None
    pending_entry_high = None
    bars_since_entry = 0

    for i in range(n):
        # 1. Ejecutar entrada pendiente (señal generada en la barra anterior,
        #    ya cerrada) en la apertura de la barra actual.
        if pending_entry and not in_position:
            entries.iloc[i] = True
            in_position = True
            entry_high = pending_entry_high
            bars_since_entry = 0
            pending_entry = False
        elif in_position:
            bars_since_entry += 1
            if close_vals[i] > entry_high or bars_since_entry >= hold_max:
                exits.iloc[i] = True
                in_position = False
                entry_high = None

        # 2. Evaluar la señal de capitulación en la barra actual (ya cerrada)
        #    para, en su caso, entrar en la apertura de la barra siguiente.
        if not in_position and not pending_entry:
            if cond_vals[i]:
                pending_entry = True
                pending_entry_high = high_vals[i]

    return entries, exits