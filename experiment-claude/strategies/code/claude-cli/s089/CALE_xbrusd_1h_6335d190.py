import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_objetivo": (4, 5, "int"),      # 4=jueves, 5=viernes (ISO weekday)
    "hora_ini": (8, 20, "int"),         # inicio de la ventana horaria (0-23)
    "ret_n": (4, 24, "int"),            # barras para medir debilidad previa
    "hold_bars": (6, 72, "int"),        # barras que se mantiene la posición
    "sl_pct": (0.01, 0.08, "float"),    # stop loss porcentual
}


def indicators(df, dia_objetivo, hora_ini, ret_n, hold_bars, sl_pct):
    idx = df.index
    dia_semana = pd.Series(idx.weekday, index=idx)  # lunes=0 ... domingo=6

    hora = pd.Series(idx.hour, index=idx)
    hora_fin = (hora_ini + 2) % 24
    if hora_ini < hora_fin:
        en_ventana = (hora >= hora_ini) & (hora < hora_fin)
    else:
        en_ventana = (hora >= hora_ini) | (hora < hora_fin)
    en_ventana = pd.Series(en_ventana, index=idx)

    close = df["close"]
    ret_prev = close.shift(1) / close.shift(1 + ret_n) - 1.0
    ret_prev = ret_prev.reindex(idx)

    dia_target = float(dia_objetivo)
    es_dia_objetivo = (dia_semana == dia_target).astype(float)

    out = pd.DataFrame(index=idx)
    out["dia_semana"] = dia_semana.astype(float)
    out["es_dia_objetivo"] = es_dia_objetivo
    out["en_ventana"] = en_ventana.astype(float)
    out["ret_prev"] = ret_prev
    out["debilidad_previa"] = (ret_prev < 0).astype(float)

    return out


def generate_signals(df, dia_objetivo, hora_ini, ret_n, hold_bars, sl_pct):
    ind = indicators(df, dia_objetivo, hora_ini, ret_n, hold_bars, sl_pct)

    condicion_entrada = (
        (ind["es_dia_objetivo"] == 1.0)
        & (ind["en_ventana"] == 1.0)
        & (ind["debilidad_previa"] == 1.0)
    ).fillna(False)

    n = len(df)
    close = df["close"].to_numpy()
    entradas_arr = np.zeros(n, dtype=bool)
    salidas_arr = np.zeros(n, dtype=bool)

    cond_arr = condicion_entrada.to_numpy()

    en_posicion = False
    barras_en_pos = 0
    entry_price = np.nan

    for i in range(n):
        if en_posicion:
            barras_en_pos += 1
            precio_actual = close[i]
            toco_sl = precio_actual < entry_price * (1.0 - sl_pct)
            cumplio_hold = barras_en_pos >= hold_bars
            if toco_sl or cumplio_hold:
                salidas_arr[i] = True
                en_posicion = False
                barras_en_pos = 0
                entry_price = np.nan
        else:
            if cond_arr[i]:
                entradas_arr[i] = True
                en_posicion = True
                barras_en_pos = 0
                entry_price = close[i]

    entradas = pd.Series(entradas_arr, index=df.index)
    salidas = pd.Series(salidas_arr, index=df.index)

    return entradas, salidas