import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_ventana": (18, 23, "int"),
    "k_desplazamiento": (0.8, 3.0, "float"),
    "n_lookback": (10, 60, "int"),
    "hold_bars": (4, 14, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr


def indicators(df, hora_ventana, k_desplazamiento, n_lookback, hold_bars):
    hour = df.index.hour

    ret = df["close"].pct_change()
    tr = _true_range(df)

    # Mediana del rango verdadero de las últimas N barras de esa misma hora
    # (solo usando historia pasada, sin mirar la barra actual más allá de lo cerrado)
    same_hour_mask = pd.Series(hour, index=df.index) == hora_ventana
    tr_same_hour = tr.where(same_hour_mask)
    tr_same_hour_median = tr_same_hour.ffill().rolling(n_lookback, min_periods=3).median().shift(1)

    # Mediana de volumen de N días para esa misma hora (vacío de liquidez)
    vol_same_hour = df["volume"].where(same_hour_mask)
    vol_same_hour_median = vol_same_hour.ffill().rolling(n_lookback, min_periods=3).median().shift(1)

    desplazamiento = ret.abs() / tr_same_hour_median.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["hour"] = hour
    out["ret"] = ret
    out["tr"] = tr
    out["tr_same_hour_median"] = tr_same_hour_median
    out["volume"] = df["volume"]
    out["vol_same_hour_median"] = vol_same_hour_median
    out["desplazamiento"] = desplazamiento
    out["es_ventana"] = same_hour_mask
    return out


def generate_signals(df, hora_ventana, k_desplazamiento, n_lookback, hold_bars):
    ind = indicators(df, hora_ventana, k_desplazamiento, n_lookback, hold_bars)

    es_ventana = ind["es_ventana"]
    ret_negativo = ind["ret"] < 0
    desplazamiento_grande = ind["desplazamiento"] > k_desplazamiento
    volumen_bajo = ind["volume"] < ind["vol_same_hour_median"]

    señal_barra_cerrada = es_ventana & ret_negativo & desplazamiento_grande & volumen_bajo
    señal_barra_cerrada = señal_barra_cerrada.fillna(False)

    # Entrar en la apertura de la barra siguiente a la señal
    entries = señal_barra_cerrada.shift(1).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    close_prev_al_desplazamiento = df["close"].shift(2)  # cierre previo a la barra del desplazamiento
    recupera_cierre_previo = df["close"] >= close_prev_al_desplazamiento

    in_position = False
    bars_in_trade = 0
    entry_idx = None

    entries_arr = entries.values
    close_vals = df["close"].values
    close_prev_vals = close_prev_al_desplazamiento.values
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                in_position = True
                bars_in_trade = 0
                entry_idx = i
        else:
            bars_in_trade += 1
            recupera = (
                not np.isnan(close_prev_vals[entry_idx])
                and close_vals[i] >= close_prev_vals[entry_idx]
            )
            if bars_in_trade >= hold_bars or recupera:
                exits_arr[i] = True
                in_position = False

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits