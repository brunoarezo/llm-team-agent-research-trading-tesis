import pandas as pd
import numpy as np

PARAM_SPACE = {
    "w": (6, 24, "int"),
    "u": (0.15, 0.38, "float"),
    "z": (0.5, 1.5, "float"),
    "h": (3, 12, "int"),
}


def indicators(df, w, u, z, h):
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    # Retorno sobre la ventana w, normalizado por ATR(20)
    tr = pd.concat([
        (df["high"] - df["low"]),
        (df["high"] - close.shift(1)).abs(),
        (df["low"] - close.shift(1)).abs(),
    ], axis=1).max(axis=1)
    atr20 = tr.rolling(20, min_periods=20).mean()
    ret_w = close / close.shift(w) - 1
    momentum_norm = ret_w / (atr20 / close)

    # Desequilibrio de actividad firmado VI(w)
    up_vol = volume.where(close > open_, 0.0)
    down_vol = volume.where(close < open_, 0.0)
    sum_up_w = up_vol.rolling(w).sum()
    sum_down_w = down_vol.rolling(w).sum()
    sum_vol_w = volume.rolling(w).sum()
    vi_w = (sum_up_w - sum_down_w) / sum_vol_w

    # Desequilibrio de actividad de la ventana corta fija de 3 barras (salida)
    sum_up_3 = up_vol.rolling(3).sum()
    sum_down_3 = down_vol.rolling(3).sum()
    sum_vol_3 = volume.rolling(3).sum()
    vi_3 = (sum_up_3 - sum_down_3) / sum_vol_3

    out = pd.DataFrame(index=df.index)
    out["momentum_norm"] = momentum_norm
    out["vi_w"] = vi_w
    out["vi_3"] = vi_3
    out["atr20"] = atr20
    return out


def generate_signals(df, w, u, z, h):
    ind = indicators(df, w, u, z, h)
    close = df["close"]

    # La hora del bróker: se asume que el índice tiene info de hora
    hour = pd.Series(df.index, index=df.index).apply(
        lambda ts: ts.hour if hasattr(ts, "hour") else -1
    )
    not_midnight = hour != 0

    cond_momentum = ind["momentum_norm"] >= z
    cond_vi = ind["vi_w"] >= u

    raw_entry = cond_momentum & cond_vi & not_midnight
    raw_entry = raw_entry.fillna(False)

    vi3_crossdown = ind["vi_3"] <= 0
    vi3_crossdown = vi3_crossdown.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0
    pending_exit = False  # si la salida cae en barra 00:00, se posterga

    idx = df.index

    for i in range(n):
        if pending_exit:
            # Ejecutar la salida postergada en esta barra (04:00 esperado)
            exits.iloc[i] = True
            in_position = False
            bars_in_pos = 0
            pending_exit = False
            continue

        if in_position:
            bars_in_pos += 1
            do_exit = False
            if vi3_crossdown.iloc[i]:
                do_exit = True
            elif bars_in_pos >= h:
                do_exit = True

            if do_exit:
                if hour.iloc[i] == 0:
                    pending_exit = True
                else:
                    exits.iloc[i] = True
                    in_position = False
                    bars_in_pos = 0
        else:
            if raw_entry.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_pos = 0

    return entries, exits