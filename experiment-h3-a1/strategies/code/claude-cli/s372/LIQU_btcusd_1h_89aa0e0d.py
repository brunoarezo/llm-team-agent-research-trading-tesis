import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_dias": (10, 80, "int"),
    "umbral_tics": (0.3, 0.95, "float"),
    "k_barras": (1, 8, "int"),
    "hold_max": (6, 40, "int"),
}


def _hora_ventana(idx):
    # domingo (weekday=6) horas 12-20 UTC
    return (idx.weekday == 6) & (idx.hour >= 12) & (idx.hour <= 20)


def _tics_rel(df, n_dias):
    hour = df.index.hour
    vol = df["volume"]
    n = len(df)
    mediana_hora = np.full(n, np.nan)

    # Para cada hora del día, construimos la serie de volumen de esa hora
    # y calculamos la mediana rodante de las ultimas n_dias observaciones
    # de esa misma hora, usando solo datos ya cerrados (shift(1)).
    for h in range(24):
        mask_h = hour == h
        if not mask_h.any():
            continue
        posiciones = np.where(mask_h)[0]
        serie_h = vol.iloc[posiciones]
        mediana_h = serie_h.rolling(window=n_dias, min_periods=5).median().shift(1)
        mediana_hora[posiciones] = mediana_h.values

    mediana_hora_s = pd.Series(mediana_hora, index=df.index)
    tics_rel = vol / mediana_hora_s.replace(0, np.nan)
    return tics_rel


def indicators(df, n_dias, umbral_tics, k_barras, hold_max):
    tics_rel = _tics_rel(df, n_dias)
    ret_acum_k = df["close"].pct_change(periods=k_barras)
    en_ventana = pd.Series(_hora_ventana(df.index), index=df.index)

    out = pd.DataFrame(index=df.index)
    out["tics_rel"] = tics_rel
    out["ret_acum_k"] = ret_acum_k
    out["en_ventana_iliquidez"] = en_ventana.astype(float)
    return out


def generate_signals(df, n_dias, umbral_tics, k_barras, hold_max):
    ind = indicators(df, n_dias, umbral_tics, k_barras, hold_max)
    tics_rel = ind["tics_rel"]
    ret_acum_k = ind["ret_acum_k"]
    en_ventana = ind["en_ventana_iliquidez"] > 0.5

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    condicion_entrada = (
        en_ventana
        & (tics_rel < umbral_tics)
        & (ret_acum_k < 0)
        & tics_rel.notna()
        & ret_acum_k.notna()
    )

    hora_salida = 2  # 02 UTC lunes

    in_position = False
    entry_pos = -1

    cond_arr = condicion_entrada.values
    tics_arr = tics_rel.values
    idx = df.index
    weekday_arr = idx.weekday
    hour_arr = idx.hour

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if cond_arr[i]:
                entries_arr[i] = True
                in_position = True
                entry_pos = i
        else:
            es_lunes_hora_salida = (weekday_arr[i] == 0) and (hour_arr[i] >= hora_salida)
            flujo_volvio = (not np.isnan(tics_arr[i])) and (tics_arr[i] > 1.0)
            tiempo_max = (i - entry_pos) >= hold_max

            if es_lunes_hora_salida or flujo_volvio or tiempo_max:
                exits_arr[i] = True
                in_position = False
                entry_pos = -1

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits