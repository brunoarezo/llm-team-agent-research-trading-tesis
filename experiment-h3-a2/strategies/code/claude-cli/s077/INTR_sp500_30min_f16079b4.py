import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "minutos_antes_cierre": (30, 150, "int"),
    "umbral_caida": (0.1, 2.0, "float"),
    "hold_barras": (1, 10, "int"),
    "stop_atr": (0.5, 5.0, "float"),
    "atr_periodo": (10, 96, "int"),
}

# Cierre aproximado de la sesión de contado americana en minutos UTC (20:00 UTC).
_CIERRE_SESION_MIN = 20 * 60


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, minutos_antes_cierre, umbral_caida, hold_barras, stop_atr, atr_periodo):
    # Fecha de sesión de cada barra, usada solo para localizar la primera
    # barra del día (apertura de sesión), que ya ha ocurrido en el pasado
    # respecto a cualquier barra posterior del mismo día.
    session_date = df.index.normalize()
    open_dia = df.groupby(session_date)["open"].transform("first")

    ret_acum_sesion = (df["close"] / open_dia - 1.0) * 100.0
    # Solo se usa el retorno acumulado hasta la barra YA CERRADA anterior.
    ret_acum_barra_anterior = ret_acum_sesion.shift(1)

    tr = _true_range(df)
    atr = tr.rolling(window=atr_periodo, min_periods=atr_periodo).mean()

    minuto_dia = df.index.hour * 60 + df.index.minute
    objetivo_min = _CIERRE_SESION_MIN - minutos_antes_cierre
    objetivo_min_redondeado = int(round(objetivo_min / 30.0) * 30)
    es_barra_entrada = (minuto_dia == objetivo_min_redondeado)

    out = pd.DataFrame(index=df.index)
    out["open_dia"] = open_dia
    out["ret_acum_sesion"] = ret_acum_sesion
    out["ret_acum_barra_anterior"] = ret_acum_barra_anterior
    out["atr"] = atr
    out["minuto_dia"] = minuto_dia.astype(float)
    out["objetivo_min_redondeado"] = float(objetivo_min_redondeado)
    out["es_barra_entrada"] = es_barra_entrada.astype(float)
    out["sesion_negativa"] = (ret_acum_barra_anterior < -umbral_caida).astype(float)
    return out


def generate_signals(df, minutos_antes_cierre, umbral_caida, hold_barras, stop_atr, atr_periodo):
    ind = indicators(df, minutos_antes_cierre, umbral_caida, hold_barras, stop_atr, atr_periodo)

    atr_valido = ind["atr"].notna()
    entries = (ind["es_barra_entrada"] > 0) & (ind["sesion_negativa"] > 0) & atr_valido
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    close = df["close"].to_numpy()
    low = df["low"].to_numpy()
    atr_vals = ind["atr"].to_numpy()

    entry_idx = np.flatnonzero(entries.to_numpy())

    for i in entry_idx:
        stop_level = close[i] - stop_atr * atr_vals[i]
        limite = min(i + hold_barras, n - 1)
        salida_idx = limite
        for j in range(i + 1, limite + 1):
            if low[j] <= stop_level:
                salida_idx = j
                break
        exits.iloc[salida_idx] = True

    return entries, exits