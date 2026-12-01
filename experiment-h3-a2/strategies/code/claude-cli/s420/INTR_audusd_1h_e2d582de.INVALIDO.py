import pandas as pd
import numpy as np

PARAM_SPACE = {
    "barras_caida": (1, 4, "int"),
    "umbral_atr": (0.5, 2.5, "float"),
    "mult_rango": (0.8, 2.5, "float"),
    "hold_bars": (2, 14, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, barras_caida, umbral_atr, mult_rango, hold_bars):
    close = df["close"]

    tr = _true_range(df)
    atr = tr.rolling(window=24, min_periods=24).mean()
    # ATR disponible hasta la barra anterior (sin usar la barra actual)
    atr_prev = atr.shift(1)
    atr_pct_prev = atr_prev / close.shift(1)

    ret_n = close.pct_change(barras_caida)

    rango = df["high"] - df["low"]
    rango_mediana = rango.rolling(window=24, min_periods=24).median().shift(1)
    rango_ratio = rango / rango_mediana

    hour = pd.Series(df.index.hour, index=df.index)
    weekday = pd.Series(df.index.dayofweek, index=df.index)

    en_ventana = hour.isin([22, 23])
    inicio_semana = weekday.isin([0, 1])  # lunes=0, martes=1

    ref_close = close.shift(barras_caida)

    out = pd.DataFrame(index=df.index)
    out["atr_pct_prev"] = atr_pct_prev
    out["ret_n"] = ret_n
    out["umbral_negativo"] = -umbral_atr * atr_pct_prev
    out["rango_ratio"] = rango_ratio
    out["en_ventana"] = en_ventana.astype(float)
    out["inicio_semana"] = inicio_semana.astype(float)
    out["ref_close"] = ref_close
    return out


def generate_signals(df, barras_caida, umbral_atr, mult_rango, hold_bars):
    ind = indicators(df, barras_caida, umbral_atr, mult_rango, hold_bars)
    close = df["close"]

    condicion_caida = ind["ret_n"] < ind["umbral_negativo"]
    condicion_rango = ind["rango_ratio"] > mult_rango
    condicion_ventana = ind["en_ventana"] > 0.5
    condicion_dia = ind["inicio_semana"] > 0.5

    datos_validos = ind["atr_pct_prev"].notna() & ind["ret_n"].notna() & ind["rango_ratio"].notna()

    entries_raw = (
        condicion_ventana
        & condicion_dia
        & condicion_caida
        & condicion_rango
        & datos_validos
    ).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0
    nivel_recuperacion = np.nan

    entries_arr = entries_raw.to_numpy()
    close_arr = close.to_numpy()
    ref_close_arr = ind["ref_close"].to_numpy()
    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            recupero = (not np.isnan(nivel_recuperacion)) and (close_arr[i] >= nivel_recuperacion)
            tiempo_cumplido = barras_en_posicion >= hold_bars
            if recupero or tiempo_cumplido:
                exits_out[i] = True
                en_posicion = False
                barras_en_posicion = 0
                nivel_recuperacion = np.nan
        else:
            if entries_arr[i]:
                entries_out[i] = True
                en_posicion = True
                barras_en_posicion = 0
                nivel_recuperacion = ref_close_arr[i]

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits