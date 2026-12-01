import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k": (2, 6, "int"),
    "m": (10, 26, "int"),
}

# Constante de escala UNICA, compartida por entrada y salida. No es parametro,
# no se optimiza y no aparece en PARAM_SPACE.
_C = 0.25
_HORAS_BROKER = (8, 12, 16, 20)
_ATR_WINDOW = 50
_BARRAS_TENENCIA = 9


def _nivel_k(df, k):
    dia = df.index.floor("D")
    low_diario = df["low"].groupby(dia).min()
    minimo_k_dias = low_diario.rolling(window=k, min_periods=k).min().shift(1)
    nivel = pd.Series(dia.map(minimo_k_dias).values, index=df.index)
    return nivel


def _atr50(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=_ATR_WINDOW, min_periods=_ATR_WINDOW).mean().shift(1)
    return atr


def indicators(df, k, m):
    nivel_k = _nivel_k(df, k)
    atr50 = _atr50(df)

    atacado = df["low"] < nivel_k
    defendido = df["close"] >= (nivel_k - _C * atr50)
    evento = (atacado & defendido).fillna(False)

    sin_evento_reciente = (
        evento.shift(1).rolling(window=m, min_periods=1).sum().fillna(0) == 0
    )

    hora = pd.Series(df.index.hour, index=df.index)
    hora_ok = hora.isin(_HORAS_BROKER)

    out = pd.DataFrame(index=df.index)
    out["nivel_k"] = nivel_k
    out["atr50"] = atr50
    out["dist_al_nivel"] = df["close"] - nivel_k
    out["evento"] = evento.astype(float)
    out["sin_evento_reciente"] = sin_evento_reciente.astype(float)
    out["hora_ok"] = hora_ok.astype(float)
    return out


def generate_signals(df, k, m):
    nivel_k = _nivel_k(df, k)
    atr50 = _atr50(df)

    atacado = df["low"] < nivel_k
    defendido = df["close"] >= (nivel_k - _C * atr50)
    evento = (atacado & defendido).fillna(False)

    sin_evento_reciente = (
        evento.shift(1).rolling(window=m, min_periods=1).sum().fillna(0) == 0
    )

    hora = pd.Series(df.index.hour, index=df.index)
    hora_ok = hora.isin(_HORAS_BROKER)

    candidato_entrada = (hora_ok & evento & sin_evento_reciente).fillna(False)

    n = len(df)
    close_arr = df["close"].to_numpy()
    nivel_arr = nivel_k.to_numpy()
    atr_arr = atr50.to_numpy()
    hora_arr = hora.to_numpy()
    candidato_arr = candidato_entrada.to_numpy()

    entradas_arr = np.zeros(n, dtype=bool)
    salidas_arr = np.zeros(n, dtype=bool)

    en_posicion = False
    nivel_entrada = np.nan
    atr_entrada = np.nan
    barra_entrada = -1
    salida_pendiente = False

    for i in range(n):
        if en_posicion:
            operable = hora_arr[i] != 0
            barras_mantenidas = i - barra_entrada

            if salida_pendiente:
                if operable:
                    salidas_arr[i] = True
                    en_posicion = False
                    salida_pendiente = False
                continue

            cond_a = close_arr[i] >= (nivel_entrada + 4 * _C * atr_entrada)
            cond_b = close_arr[i] < (nivel_entrada - 4 * _C * atr_entrada)
            cond_c = barras_mantenidas >= _BARRAS_TENENCIA
            dispara = bool(cond_a or cond_b or cond_c)

            if dispara:
                if operable:
                    salidas_arr[i] = True
                    en_posicion = False
                else:
                    salida_pendiente = True
        else:
            if candidato_arr[i] and not math.isnan(nivel_arr[i]) and not math.isnan(atr_arr[i]):
                entradas_arr[i] = True
                en_posicion = True
                nivel_entrada = nivel_arr[i]
                atr_entrada = atr_arr[i]
                barra_entrada = i

    entries = pd.Series(entradas_arr, index=df.index)
    exits = pd.Series(salidas_arr, index=df.index)
    return entries, exits