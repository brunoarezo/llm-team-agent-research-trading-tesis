import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dow_mask": (1, 31, "int"),       # bitmask lun=1,mar=2,mie=4,jue=8,vie=16
    "hora_ini": (0, 21, "int"),       # hora de inicio de la ventana (UTC, según índice)
    "k_sigma_in": (0.3, 3.0, "float"),# múltiplo de sigma para la caída de entrada
    "k_sigma_out": (0.3, 3.0, "float"),# múltiplo de sigma para el objetivo de salida
    "hold_bars": (2, 24, "int"),      # barras máximas en la posición
}


def _dow_set_from_mask(dow_mask):
    # bits: 0=lunes,1=martes,2=miercoles,3=jueves,4=viernes
    dias = []
    for i in range(5):
        if dow_mask & (1 << i):
            dias.append(i)
    return set(dias)


def indicators(df, dow_mask, hora_ini, k_sigma_in, k_sigma_out, hold_bars):
    close = df["close"]

    ret_1h = close.pct_change()
    sigma = ret_1h.rolling(window=120, min_periods=30).std()

    dow = df.index.dayofweek
    hour = df.index.hour

    fecha = df.index.normalize()
    fecha_arr = fecha.values
    close_arr = close.values
    n = len(df)

    primera_barra_close = np.full(n, np.nan)
    dia_actual = None
    ultimo_close_dia = np.nan
    for i in range(n):
        if fecha_arr[i] != dia_actual:
            dia_actual = fecha_arr[i]
            ultimo_close_dia = close_arr[i - 1] if i > 0 else np.nan
            primer_close_actual = close_arr[i]
        primera_barra_close[i] = primer_close_actual

    ret_intradia = (close.values - primera_barra_close) / primera_barra_close

    dow_set = _dow_set_from_mask(dow_mask)
    en_dia = pd.Series(dow, index=df.index).isin(dow_set)
    en_hora = (hour >= hora_ini) & (hour < hora_ini + 2)
    en_ventana = en_dia & pd.Series(en_hora, index=df.index)

    ret_intradia_s = pd.Series(ret_intradia, index=df.index)

    ind = pd.DataFrame(index=df.index)
    ind["sigma_horaria"] = sigma
    ind["ret_intradia"] = ret_intradia_s
    ind["en_ventana"] = en_ventana.astype(float)
    ind["umbral_entrada"] = -k_sigma_in * sigma
    ind["umbral_salida"] = k_sigma_out * sigma

    return ind


def generate_signals(df, dow_mask, hora_ini, k_sigma_in, k_sigma_out, hold_bars):
    ind = indicators(df, dow_mask, hora_ini, k_sigma_in, k_sigma_out, hold_bars)
    close = df["close"]
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    condicion_entrada = (
        (ind["en_ventana"] > 0.5)
        & (ind["ret_intradia"] < ind["umbral_entrada"])
        & ind["sigma_horaria"].notna()
        & (ind["sigma_horaria"] > 0)
    )

    en_posicion = False
    barras_en_posicion = 0
    precio_entrada = np.nan
    sigma_entrada = np.nan

    close_arr = close.values
    cond_arr = condicion_entrada.values
    sigma_arr = ind["sigma_horaria"].values
    k_out = k_sigma_out

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            ret_desde_entrada = (close_arr[i] - precio_entrada) / precio_entrada
            objetivo = k_out * sigma_entrada if not np.isnan(sigma_entrada) else np.inf
            salida_por_objetivo = (not np.isnan(objetivo)) and (ret_desde_entrada > objetivo)
            salida_por_tiempo = barras_en_posicion >= hold_bars
            if salida_por_objetivo or salida_por_tiempo:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0
                precio_entrada = np.nan
                sigma_entrada = np.nan
        else:
            if cond_arr[i]:
                entries.iloc[i] = True
                en_posicion = True
                barras_en_posicion = 0
                precio_entrada = close_arr[i]
                sigma_entrada = sigma_arr[i]

    return entries, exits