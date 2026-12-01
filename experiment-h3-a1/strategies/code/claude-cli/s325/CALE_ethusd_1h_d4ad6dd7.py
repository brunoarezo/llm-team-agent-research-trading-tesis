import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (4, 6, "int"),
    "hora_entrada": (12, 23, "int"),
    "hold_bars": (12, 48, "int"),
    "ultimas_n": (3, 24, "int"),
    "umbral_caida": (0.02, 0.15, "float"),
}


def indicators(df, dia_entrada, hora_entrada, hold_bars, ultimas_n, umbral_caida):
    close = df["close"]
    ret_ultimas_n = close.pct_change(ultimas_n)

    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["dayofweek"] = dow
    out["hour"] = hour
    out["ret_ultimas_n"] = ret_ultimas_n
    out["cascada_activa"] = (ret_ultimas_n < -umbral_caida).astype(float)
    return out


def generate_signals(df, dia_entrada, hora_entrada, hold_bars, ultimas_n, umbral_caida):
    close = df["close"]
    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    ret_ultimas_n = close.pct_change(ultimas_n)
    sin_cascada = ~(ret_ultimas_n < -umbral_caida)

    es_barra_entrada = (dow == dia_entrada) & (hour == hora_entrada)

    entries = (es_barra_entrada & sin_cascada).fillna(False)
    entries = entries.astype(bool)

    idx_pos = pd.Series(np.arange(len(df)), index=df.index)
    exit_pos = idx_pos.where(entries.values).ffill().fillna(-1) + hold_bars
    exits = (idx_pos == exit_pos)
    exits = exits.fillna(False).astype(bool)

    return entries, exits