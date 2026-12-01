import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (18, 23, "int"),      # hora UTC del cierre de la sesión americana
    "hora_apertura": (0, 6, "int"),      # hora UTC de la reapertura asiática
    "filtro_extremo": (0.1, 2.0, "float"),  # múltiplo de ATR bajo el máximo del día
    "atr_n": (5, 30, "int"),             # nº de barras para el ATR
    "hold_max": (4, 48, "int"),          # nº máximo de barras en la operación (salida forzosa)
}


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_n, min_periods=atr_n).mean()


def indicators(df, hora_cierre, hora_apertura, filtro_extremo, atr_n, hold_max):
    atr = _atr(df, atr_n)

    # Máximo del día de negociación calculado de forma causal (running max),
    # nunca el máximo de toda la serie.
    day_key = df.index.normalize()
    day_high_running = df["high"].groupby(day_key).cummax()

    umbral_extremo = day_high_running - filtro_extremo * atr
    margen_extremo = df["close"] - umbral_extremo

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["day_high_running"] = day_high_running
    out["umbral_extremo"] = umbral_extremo
    out["margen_extremo"] = margen_extremo
    out["hora"] = df.index.hour.to_numpy()
    return out


def generate_signals(df, hora_cierre, hora_apertura, filtro_extremo, atr_n, hold_max):
    ind = indicators(df, hora_cierre, hora_apertura, filtro_extremo, atr_n, hold_max)

    hora = ind["hora"]
    es_hora_cierre = hora == hora_cierre
    es_hora_apertura = hora == hora_apertura
    no_extremo = df["close"] < ind["umbral_extremo"]  # NaN -> False mientras el ATR calienta

    señal_entrada = (es_hora_cierre & no_extremo).to_numpy()
    señal_salida_normal = es_hora_apertura.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    en_posicion = False
    barras_en_posicion = 0

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            if señal_salida_normal[i] or barras_en_posicion >= hold_max:
                exits[i] = True
                en_posicion = False
                barras_en_posicion = 0
                continue

        if not en_posicion and señal_entrada[i]:
            entries[i] = True
            en_posicion = True
            barras_en_posicion = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits