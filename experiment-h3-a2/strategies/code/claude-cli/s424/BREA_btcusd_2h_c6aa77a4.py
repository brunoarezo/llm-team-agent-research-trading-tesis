import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_barras": (8, 48, "int"),
    "margen_atr": (0.0, 0.8, "float"),
    "atr_barras": (8, 60, "int"),
    "empuje_min": (0.5, 2.0, "float"),
    "hold_max": (4, 30, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, ventana_barras, margen_atr, atr_barras, empuje_min, hold_max):
    high = df["high"]
    close = df["close"]

    tr = _true_range(df)
    atr = tr.rolling(window=atr_barras, min_periods=atr_barras).mean()

    # Máximo de las últimas `ventana_barras` barras, excluyendo la barra actual.
    maxima_24h = high.rolling(window=ventana_barras, min_periods=ventana_barras).max().shift(1)

    nivel_ruptura = maxima_24h + margen_atr * atr
    empuje_barra = tr / atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["maxima_24h"] = maxima_24h
    out["nivel_ruptura"] = nivel_ruptura
    out["true_range"] = tr
    out["empuje_barra"] = empuje_barra
    out["umbral_empuje"] = empuje_min
    out["close"] = close
    return out


def generate_signals(df, ventana_barras, margen_atr, atr_barras, empuje_min, hold_max):
    ind = indicators(df, ventana_barras, margen_atr, atr_barras, empuje_min, hold_max)

    close = df["close"]
    maxima_24h = ind["maxima_24h"]
    nivel_ruptura = ind["nivel_ruptura"]
    empuje_barra = ind["empuje_barra"]

    valido = maxima_24h.notna() & nivel_ruptura.notna() & empuje_barra.notna()

    condicion_ruptura = close > nivel_ruptura
    condicion_empuje = empuje_barra > empuje_min

    entries = (condicion_ruptura & condicion_empuje & valido).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0
    nivel_soporte = np.nan

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    maxima_arr = maxima_24h.to_numpy()

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            salida_por_nivel = close_arr[i] < nivel_soporte
            salida_por_tiempo = barras_en_posicion >= hold_max
            if salida_por_nivel or salida_por_tiempo:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0
                nivel_soporte = np.nan
                # Permite reentrada en la misma barra de salida si vuelve a romper.
                if entries_arr[i] and not np.isnan(maxima_arr[i]):
                    en_posicion = True
                    barras_en_posicion = 0
                    nivel_soporte = maxima_arr[i]
                else:
                    entries.iloc[i] = False
            else:
                entries.iloc[i] = False
        else:
            if entries_arr[i] and not np.isnan(maxima_arr[i]):
                en_posicion = True
                barras_en_posicion = 0
                nivel_soporte = maxima_arr[i]
            else:
                entries.iloc[i] = False

    return entries, exits