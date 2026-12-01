import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k": (5, 30, "int"),
    "m": (8, 35, "int"),
}

_BUFFER = 0.6  # colchon constante sobre ATR rezagado, no es parametro libre
_BPS_COST_HINT = None  # no usado; coste se maneja fuera del contrato


def _broker_hour(df):
    # Hora de broker: se asume que el indice del df ya esta en hora de broker.
    return df.index.hour


def indicators(df, k, m):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    tr_pct = (high - low) / close

    # atr_lag: media de tr_pct sobre t-k-20..t-k-1, rezagada respecto a la senal
    atr_lag = tr_pct.rolling(window=20, min_periods=20).mean().shift(k)

    # techo_k: maximo de close sobre t-k..t-1 (NO incluye la barra actual)
    techo_k = close.shift(1).rolling(window=k, min_periods=k).max()

    umbral_conquista = techo_k * (1.0 + _BUFFER * atr_lag)
    conquista = (close >= umbral_conquista) & umbral_conquista.notna()

    # minimo de close para el rastro de salida (round(k/2) barras anteriores, excluye la actual)
    k_half = max(1, int(round(k / 2.0)))
    min_close_salida = close.shift(1).rolling(window=k_half, min_periods=k_half).min()

    out = pd.DataFrame(index=df.index)
    out["tr_pct"] = tr_pct
    out["atr_lag"] = atr_lag
    out["techo_k"] = techo_k
    out["umbral_conquista"] = umbral_conquista
    out["conquista"] = conquista.astype(float)
    out["min_close_salida"] = min_close_salida
    out["broker_hour"] = _broker_hour(df).astype(float)

    return out


def generate_signals(df, k, m):
    close = df["close"]
    n = len(df)

    ind = indicators(df, k, m)
    conquista = ind["conquista"].fillna(0).astype(bool)
    min_close_salida = ind["min_close_salida"]
    broker_hour = ind["broker_hour"]

    allowed_hours = {8, 12, 16, 20}
    hora_valida = broker_hour.isin(allowed_hours)

    # dormancia: no hubo ninguna conquista en las m barras anteriores (t-m..t-1)
    conquista_int = conquista.astype(int)
    # suma de conquistas en ventana [t-m, t-1], excluyendo t
    suma_prev_m = conquista_int.shift(1).rolling(window=m, min_periods=m).sum()
    dormancia_ok = (suma_prev_m == 0) & suma_prev_m.notna()

    entrada_cruda = conquista & dormancia_ok & hora_valida

    # Tope de reloj en barras
    tope_barras = min(int(round(1.5 * k)), 30)
    k_half = max(1, int(round(k / 2.0)))

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    min_salida_vals = min_close_salida.values
    hour_vals = broker_hour.values
    entrada_cruda_vals = entrada_cruda.values

    in_position = False
    entry_idx = -1
    pending_exit = False  # guarda de medianoche: salida pendiente de ejecutar

    for i in range(n):
        if in_position:
            should_exit = False

            # si hay una salida pendiente por guarda de medianoche en la barra anterior
            if pending_exit:
                should_exit = True
                pending_exit = False
            else:
                bars_held = i - entry_idx
                tope_cumplido = bars_held >= tope_barras

                rastro_cumplido = False
                if not np.isnan(min_salida_vals[i]):
                    rastro_cumplido = close_vals[i] < min_salida_vals[i]

                if tope_cumplido or rastro_cumplido:
                    should_exit = True

            if should_exit:
                if hour_vals[i] == 0:
                    # guarda de medianoche en la salida: no se ejecuta aqui
                    pending_exit = True
                else:
                    exits.iloc[i] = True
                    in_position = False
                    entry_idx = -1
        else:
            if entrada_cruda_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i

    return entries, exits