import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),           # periodo del ATR
    "med_n": (10, 60, "int"),          # ventana para la mediana del ATR
    "hold_bars": (2, 15, "int"),       # barras 4h que se mantiene la posicion tras el arranque de semana
    "friday_ret_threshold": (-0.03, 0.03, "float"),  # umbral de retorno acumulado del viernes
    "atr_mult": (0.7, 1.5, "float"),   # multiplicador sobre la mediana del ATR para exigir "riesgo vivo"
}


def indicators(df, atr_n, med_n, hold_bars, friday_ret_threshold, atr_mult):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # --- ATR causal (True Range con cierre previo, media movil hacia atras) ---
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_median = atr.rolling(med_n, min_periods=med_n).median()

    # --- Dia de la semana de cada barra (atributo propio de la barra, no futuro) ---
    weekday = pd.Series(df.index.weekday, index=df.index)  # lunes=0 ... viernes=4

    # --- Retorno acumulado intradia del viernes, medido desde la apertura del
    #     primer tramo de ese dia. groupby(...).transform("first") solo usa el
    #     valor del primer registro del dia, que en el orden cronologico ya
    #     ocurrio en o antes de la barra actual: no mira nada posterior. ---
    day_key = pd.Series(df.index.date, index=df.index)
    day_first_open = open_.groupby(day_key).transform("first")
    friday_ret = (close - day_first_open) / day_first_open

    # --- Arranque de nueva semana: se detecta comparando el dia de la barra
    #     ACTUAL con el de la barra ANTERIOR (shift(1), datos ya conocidos).
    #     No se usa shift(-1) ni ninguna mirada hacia adelante: si la barra
    #     previa fue viernes y la actual ya no lo es, la actual es -por
    #     construccion del propio dataframe- "la barra siguiente" a la
    #     ultima barra 4h del viernes (haya o no huecos de fin de semana o
    #     festivos de por medio). ---
    prev_weekday = weekday.shift(1)
    is_new_week_start = (prev_weekday == 4) & (weekday != 4)
    is_new_week_start = is_new_week_start.fillna(False)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_median"] = atr_median
    out["tr"] = tr
    out["weekday"] = weekday
    out["friday_ret"] = friday_ret
    out["is_new_week_start"] = is_new_week_start.astype(float)
    return out


def generate_signals(df, atr_n, med_n, hold_bars, friday_ret_threshold, atr_mult):
    ind = indicators(df, atr_n, med_n, hold_bars, friday_ret_threshold, atr_mult)

    is_new_week_start = ind["is_new_week_start"].astype(bool)

    # En la barra que abre la nueva semana, la barra INMEDIATAMENTE anterior
    # (shift(1)) es, por construccion de is_new_week_start, la ultima barra
    # 4h del viernes ya cerrada. Usar shift(1) aqui es mirar al pasado, no al
    # futuro: es exactamente "el retorno del viernes" y "el ATR del viernes"
    # tal como se conocian en el momento en que esa barra siguiente abre.
    friday_ret_prev = ind["friday_ret"].shift(1)
    atr_prev = ind["atr"].shift(1)
    atr_median_prev = ind["atr_median"].shift(1)

    cond_negative_friday = friday_ret_prev < friday_ret_threshold
    cond_high_vol = atr_prev > (atr_mult * atr_median_prev)

    entries = is_new_week_start & cond_negative_friday & cond_high_vol
    entries = entries.fillna(False).astype(bool)

    # Salida temporal fija: hold_bars barras 4h despues del arranque de
    # semana. Es un desplazamiento hacia adelante de una senal ya conocida
    # (no de precios), por lo que no introduce informacion futura.
    exits = entries.shift(hold_bars, fill_value=False).astype(bool)

    return entries, exits