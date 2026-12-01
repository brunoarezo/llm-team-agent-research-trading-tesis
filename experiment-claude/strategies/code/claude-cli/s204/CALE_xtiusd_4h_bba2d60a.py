import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),
    "act_n": (5, 30, "int"),
    "atr_n": (5, 30, "int"),
    "vol_max": (0.005, 0.05, "float"),
    "hold_bars": (1, 10, "int"),
}


def indicators(df, dia_entrada, act_n, atr_n, vol_max, hold_bars):
    idx = df.index
    dow = pd.Series(idx.dayofweek, index=idx)

    volume = df["volume"]

    # Volumen acumulado dentro del día (reinicia cada vez que cambia el día calendario)
    day_key = pd.Series(idx.date, index=idx)
    day_change = day_key.ne(day_key.shift(1))
    day_id = day_change.cumsum()
    vol_acum_dia = volume.groupby(day_id).cumsum()

    # Volumen acumulado del día en la barra final de cada día (para construir la mediana histórica
    # del mismo día de la semana), usando solo días ya completados (shift(1) sobre el agregado por día)
    vol_final_dia = vol_acum_dia.groupby(day_id).transform("last")
    es_ultima_barra_dia = day_key.ne(day_key.shift(-1).where(day_key.shift(-1).notna(), day_key + pd.Timedelta(days=999)))
    # Enfoque más simple y sin usar información futura: marcar el cambio de día siguiente
    es_ultima_barra_dia = day_change.shift(-1).fillna(True)
    # lo anterior usaría shift(-1); en su lugar reconstruimos sin mirar al futuro:
    es_ultima_barra_dia = day_change.shift(0)  # placeholder, se sobreescribe abajo

    # Reconstrucción correcta sin usar shift(-1): un día está "cerrado" cuando llegamos a la
    # primera barra del día siguiente. Por eso trabajamos con el valor de vol_final_dia conocido
    # únicamente al detectar el cambio de día (day_change), y lo propagamos hacia adelante.
    vol_final_dia_en_cambio = vol_final_dia.where(day_change, np.nan)
    vol_final_dia_en_cambio = vol_final_dia_en_cambio.shift(1)  # el cierre del día anterior, conocido al abrir uno nuevo
    historial_dias_cerrados = vol_final_dia_en_cambio.ffill()

    # Para poder comparar el volumen acumulado intradía actual contra la mediana histórica del
    # MISMO día de la semana, construimos una serie por día_id con el volumen final de cada día
    # ya cerrado, y calculamos su mediana móvil de act_n observaciones de ese mismo día de semana,
    # usando solo días previos (sin el día en curso).
    dias_unicos = day_key[day_change].index
    dow_por_dia = dow[day_change]
    vol_final_por_dia = vol_final_dia[day_change]

    df_dias = pd.DataFrame({
        "dow": dow_por_dia.values,
        "vol_final": vol_final_por_dia.values,
    }, index=dias_unicos)

    mediana_por_dow = pd.Series(index=df_dias.index, dtype=float)
    for d in range(5):
        mask_d = df_dias["dow"] == d
        serie_d = df_dias.loc[mask_d, "vol_final"]
        # mediana de las act_n observaciones PREVIAS del mismo día de semana (excluye el actual)
        mediana_d = serie_d.shift(1).rolling(window=act_n, min_periods=act_n).median()
        mediana_por_dow.loc[mask_d] = mediana_d.values

    # Propagar la mediana (calculada al inicio de cada día, con datos de días previos) a todas
    # las barras de ese día
    primer_indice_dia = day_key[day_change].index
    mediana_serie = pd.Series(np.nan, index=idx)
    mediana_serie.loc[primer_indice_dia] = mediana_por_dow.values
    mediana_serie = mediana_serie.ffill()

    # Volumen acumulado del día EN CURSO, solo con barras ya cerradas (incluye la barra actual,
    # que ya está cerrada en el momento de evaluar la señal)
    vol_acum_actual = vol_acum_dia

    ratio_actividad = vol_acum_actual / mediana_serie

    # ATR (rango verdadero medio) normalizado por el cierre, usando solo datos pasados
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        (df["high"] - df["low"]),
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()
    atr_norm = atr / df["close"]

    # Mínimo de las atr_n barras previas (sin incluir la actual), para la salida anticipada
    min_prev_n = df["low"].shift(1).rolling(window=atr_n, min_periods=atr_n).min()

    out = pd.DataFrame(index=idx)
    out["dow"] = dow
    out["vol_acum_dia"] = vol_acum_dia
    out["mediana_vol_dow"] = mediana_serie
    out["ratio_actividad"] = ratio_actividad
    out["atr"] = atr
    out["atr_norm"] = atr_norm
    out["min_prev_n"] = min_prev_n
    return out


def generate_signals(df, dia_entrada, act_n, atr_n, vol_max, hold_bars):
    ind = indicators(df, dia_entrada, act_n, atr_n, vol_max, hold_bars)

    cond_dia = ind["dow"] == dia_entrada
    cond_actividad = ind["ratio_actividad"] < 1.0
    cond_vol = ind["atr_norm"] < vol_max

    entries = (cond_dia & cond_actividad & cond_vol).fillna(False)

    n = len(df)
    exit_arr = np.zeros(n, dtype=bool)
    close = df["close"].values
    min_prev_n = ind["min_prev_n"].values
    entries_arr = entries.values

    entry_indices = np.where(entries_arr)[0]
    for i in entry_indices:
        target = i + hold_bars
        umbral_salida = min_prev_n[i]
        salida_temporal_marcada = False
        for j in range(i + 1, n):
            if not np.isnan(umbral_salida) and close[j] < umbral_salida:
                exit_arr[j] = True
                salida_temporal_marcada = True
                break
            if j >= target:
                exit_arr[j] = True
                salida_temporal_marcada = True
                break
        if not salida_temporal_marcada and n - 1 >= i + 1:
            exit_arr[n - 1] = True

    exits = pd.Series(exit_arr, index=df.index)

    return entries, exits