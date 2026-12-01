import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (14, 19, "int"),
    "hora_salida": (7, 11, "int"),
    "atr_n": (7, 30, "int"),
    "stop_atr": (1.0, 5.0, "float"),
}

def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    return atr


def indicators(df, hora_entrada, hora_salida, atr_n, stop_atr):
    atr = _atr(df, atr_n)
    hora = pd.Series(df.index.hour, index=df.index)
    stop_dist = atr * stop_atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["hora"] = hora
    out["stop_dist"] = stop_dist
    out["es_hora_entrada"] = (hora == hora_entrada).astype(int)
    out["es_hora_salida"] = (hora == hora_salida).astype(int)
    return out


def generate_signals(df, hora_entrada, hora_salida, atr_n, stop_atr):
    atr = _atr(df, atr_n)
    hora = pd.Series(df.index.hour, index=df.index)

    volumen_valido = df["volume"] > 0

    # --- Entradas: siempre en la barra de cierre de la sesión europea ---
    entries = (hora == hora_entrada) & volumen_valido
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    low = df["low"].values
    atr_vals = atr.values
    hora_vals = hora.values
    entries_vals = entries.values

    en_posicion = False
    precio_entrada = 0.0
    stop_dist_actual = 0.0

    for i in range(n):
        if not en_posicion:
            if entries_vals[i]:
                en_posicion = True
                precio_entrada = close[i]
                stop_dist_actual = atr_vals[i] * stop_atr if not math.isnan(atr_vals[i]) else np.nan
        else:
            # condicion de stop por perdida flotante (usa low de la barra actual, sin mirar al futuro)
            stop_hit = False
            if not math.isnan(stop_dist_actual):
                perdida_flotante = precio_entrada - low[i]
                if perdida_flotante > stop_dist_actual:
                    stop_hit = True

            hora_salida_hit = (hora_vals[i] == hora_salida)

            if stop_hit or hora_salida_hit:
                exits.iloc[i] = True
                en_posicion = False
                precio_entrada = 0.0
                stop_dist_actual = 0.0

    return entries, exits