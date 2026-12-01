import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_caida": (1, 5, "int"),
    "k_atr": (0.5, 2.5, "float"),
    "atr_periodo": (10, 40, "int"),
    "hold_max": (2, 10, "int"),
    "stop_atr": (0.2, 1.5, "float"),
}


def indicators(df, n_caida, k_atr, atr_periodo, hold_max, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(atr_periodo, min_periods=atr_periodo).mean()

    ret_acum = close / close.shift(n_caida) - 1.0

    vol_prev = volume.shift(1)
    vol_desacelera = (volume < vol_prev).astype(float)

    hora = pd.Series(df.index.hour, index=df.index)
    minuto = pd.Series(df.index.minute, index=df.index)
    hora_decimal = hora + minuto / 60.0

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["ret_acum"] = ret_acum
    out["umbral_caida"] = -k_atr * atr / close.shift(n_caida)
    out["vol_desacelera"] = vol_desacelera
    out["hora_decimal"] = hora_decimal
    return out


def generate_signals(df, n_caida, k_atr, atr_periodo, hold_max, stop_atr):
    close = df["close"]
    low = df["low"]
    volume = df["volume"]
    n = len(df)

    ind = indicators(df, n_caida, k_atr, atr_periodo, hold_max, stop_atr)
    atr = ind["atr"]
    ret_acum = ind["ret_acum"]

    # Identificar días de sesión para determinar inicio/fin de sesión y última hora
    dias = pd.Series(df.index.date, index=df.index)
    minutos_dia = pd.Series(df.index.hour * 60 + df.index.minute, index=df.index)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    low_vals = low.values
    atr_vals = atr.values
    ret_vals = ret_acum.values
    vol_vals = volume.values
    dias_vals = dias.values
    minutos_vals = minutos_dia.values

    en_posicion = False
    barras_en_posicion = 0
    close_pre_caida_idx = None
    entry_low = None
    entry_atr = None

    for i in range(n):
        # Determinar si esta barra es la última de su sesión (siguiente barra es otro día o fin de datos)
        es_ultima_barra_sesion = (i == n - 1) or (dias_vals[i] != dias_vals[i + 1])

        if en_posicion:
            barras_en_posicion += 1
            salida = False

            if close_pre_caida_idx is not None and close_vals[i] > close_vals[close_pre_caida_idx]:
                salida = True

            if barras_en_posicion >= hold_max:
                salida = True

            if entry_low is not None and entry_atr is not None and not np.isnan(entry_atr):
                if close_vals[i] < (entry_low - stop_atr * entry_atr):
                    salida = True

            if es_ultima_barra_sesion:
                salida = True

            if salida:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0
                close_pre_caida_idx = None
                entry_low = None
                entry_atr = None
            continue

        # Evaluar entrada solo si hay suficiente historia y no estamos en la última hora de sesión
        if i < n_caida or i < 1:
            continue
        if np.isnan(atr_vals[i]) or np.isnan(ret_vals[i]):
            continue

        minutos_restantes_dia = None
        # Buscar minuto final de la sesión actual (minuto de la última barra del día)
        j = i
        while j < n - 1 and dias_vals[j + 1] == dias_vals[i]:
            j += 1
        minuto_final_sesion = minutos_vals[j]
        dentro_ultima_hora = (minuto_final_sesion - minutos_vals[i]) < 60

        if dentro_ultima_hora:
            continue

        caida_fuerte = ret_vals[i] < -k_atr * atr_vals[i] / close_vals[i - n_caida]
        tics_desaceleran = vol_vals[i] < vol_vals[i - 1]

        if caida_fuerte and tics_desaceleran:
            entries.iloc[i] = True
            en_posicion = True
            barras_en_posicion = 0
            idx_pre_caida = max(0, i - n_caida)
            close_pre_caida_idx = idx_pre_caida
            entry_low = low_vals[i]
            entry_atr = atr_vals[i]

    return entries, exits