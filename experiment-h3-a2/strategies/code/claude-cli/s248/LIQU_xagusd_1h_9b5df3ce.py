import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (5, 50, "int"),
    "mult_vol": (1.0, 3.0, "float"),
    "pos_cierre": (0.1, 0.7, "float"),
    "k": (0.3, 3.0, "float"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, vol_n, mult_vol, pos_cierre, k, hold_bars):
    # --- volumen: media de tics/volumen hasta la barra ANTERIOR (sin lookahead) ---
    vol_sma = df["volume"].shift(1).rolling(vol_n).mean()
    vol_ratio = df["volume"] / vol_sma

    # --- ATR clásico (Wilder simplificado con media móvil, periodo fijo = 14) ---
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14).mean()

    # --- movimiento de la barra EN UNIDADES DE PRECIO (mismas unidades que ATR) ---
    # (el intento previo comparaba un retorno relativo (%) contra k*ATR, que está
    #  en unidades absolutas de precio: la condición nunca podía cumplirse porque
    #  las escalas no coinciden. Aquí ambos lados quedan en precio absoluto.)
    bar_move = df["close"] - df["open"]

    # --- posición del cierre dentro del rango de la barra (absorción) ---
    rng = df["high"] - df["low"]
    close_pos = (df["close"] - df["low"]) / rng.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["vol_sma"] = vol_sma
    out["vol_ratio"] = vol_ratio
    out["atr"] = atr
    out["bar_move"] = bar_move
    out["close_pos"] = close_pos
    out["drop_threshold"] = -k * atr
    return out


def generate_signals(df, vol_n, mult_vol, pos_cierre, k, hold_bars):
    ind = indicators(df, vol_n, mult_vol, pos_cierre, k, hold_bars)

    cond_bearish = df["close"] < df["open"]
    cond_vol = df["volume"] > (mult_vol * ind["vol_sma"])
    cond_absorbed = ind["close_pos"] > pos_cierre
    cond_drop = ind["bar_move"] < ind["drop_threshold"]

    entries = (cond_bearish & cond_vol & cond_absorbed & cond_drop).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    signal_highs = df["high"].to_numpy()
    closes = df["close"].to_numpy()
    entry_positions = np.flatnonzero(entries.to_numpy())

    for i in entry_positions:
        limit = min(i + hold_bars, n - 1)
        exit_pos = limit  # salida por tiempo, por defecto
        for j in range(i + 1, limit + 1):
            if closes[j] > signal_highs[i]:
                exit_pos = j  # salida anticipada: cierre supera el high de la señal
                break
        exits.iloc[exit_pos] = True

    entries = entries.reindex(df.index).fillna(False).astype(bool)
    exits = exits.reindex(df.index).fillna(False).astype(bool)

    return entries, exits