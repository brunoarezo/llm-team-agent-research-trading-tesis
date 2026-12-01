import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "filtro_rango": (0.5, 1.5, "float"),
    "stop_atr": (0.5, 3.0, "float"),
    "hold_bars": (1, 8, "int"),
    "hora_entrada": (18, 22, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr


def indicators(df, atr_n, filtro_rango, stop_atr, hold_bars, hora_entrada):
    tr = _true_range(df)
    # ATR calculado solo con barras ya cerradas: se desplaza una posición
    # para que el ATR "vigente" en la barra actual no incluya su propio TR.
    atr = tr.rolling(window=int(atr_n), min_periods=int(atr_n)).mean().shift(1)

    rango_barra = df["high"] - df["low"]
    punto_medio = (df["high"] + df["low"]) / 2.0

    es_no_panico = rango_barra < (filtro_rango * atr)
    cierra_fuerte = df["close"] > punto_medio

    hora = df.index.hour
    en_hora_entrada = hora == int(hora_entrada)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["rango_barra"] = rango_barra
    out["punto_medio"] = punto_medio
    out["umbral_rango"] = filtro_rango * atr
    out["es_no_panico"] = es_no_panico.astype(float)
    out["cierra_fuerte"] = cierra_fuerte.astype(float)
    out["en_hora_entrada"] = en_hora_entrada.astype(float)
    out["nivel_stop"] = df["low"] - stop_atr * atr
    return out


def generate_signals(df, atr_n, filtro_rango, stop_atr, hold_bars, hora_entrada):
    ind = indicators(df, atr_n, filtro_rango, stop_atr, hold_bars, hora_entrada)

    hora = df.index.hour
    en_hora_entrada = hora == int(hora_entrada)

    condicion_entrada = (
        en_hora_entrada
        & (ind["rango_barra"] < ind["umbral_rango"])
        & (df["close"] > ind["punto_medio"])
        & ind["atr"].notna()
    )

    entries = condicion_entrada.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entries.to_numpy())
    low_arr = df["low"].to_numpy()
    close_arr = df["close"].to_numpy()
    nivel_stop_arr = ind["nivel_stop"].to_numpy()

    hb = int(hold_bars)

    for pos in entry_positions:
        stop_nivel = nivel_stop_arr[pos]
        limite_tiempo = min(pos + hb, n - 1)
        salida_idx = limite_tiempo

        if not np.isnan(stop_nivel):
            for j in range(pos + 1, limite_tiempo + 1):
                if close_arr[j] < stop_nivel:
                    salida_idx = j
                    break

        exits.iloc[salida_idx] = True

    return entries, exits