import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dias": (1, 3, "int"),            # 1={martes}, 2={miercoles}, 3={martes,miercoles}
    "hora_entrada": (8, 22, "int"),   # hora UTC de cierre de la barra de entrada
    "hold_bars": (1, 24, "int"),      # barras de 1h que se mantiene la posicion (max 1 dia)
    "stop_pct": (0.2, 5.0, "float"),  # % de caida desde el precio de entrada para el stop
    "umbral_caida": (0.2, 5.0, "float"),  # % minimo (en negativo) tolerado del dia anterior
}


def _dias_a_conjunto(dias):
    d = int(round(dias))
    if d <= 1:
        return {1}          # martes
    elif d == 2:
        return {2}          # miercoles
    else:
        return {1, 2}        # martes y miercoles


def indicators(df, dias, hora_entrada, hold_bars, stop_pct, umbral_caida):
    idx = df.index
    close = df["close"]

    # Cierre diario (dia natural) y retorno diario en %, usando solo datos ya cerrados.
    day_key = idx.normalize()
    daily_close = close.groupby(day_key).last()
    daily_ret_pct = daily_close.pct_change() * 100.0

    # Retorno del dia natural anterior, ya materializado: se desplaza 1 dia (causal,
    # el valor del dia D-1 queda asignado a las barras del dia D, nunca al reves).
    prev_day_ret_pct = daily_ret_pct.shift(1)
    ret_dia_anterior = pd.Series(day_key, index=idx).map(prev_day_ret_pct)

    out = pd.DataFrame(
        {
            "ret_dia_anterior_pct": ret_dia_anterior,
            "hora": pd.Series(idx.hour, index=idx, dtype=float),
            "dia_semana": pd.Series(idx.dayofweek, index=idx, dtype=float),
        },
        index=idx,
    )
    return out


def generate_signals(df, dias, hora_entrada, hold_bars, stop_pct, umbral_caida):
    ind = indicators(df, dias, hora_entrada, hold_bars, stop_pct, umbral_caida)

    dias_validos = _dias_a_conjunto(dias)
    hora_objetivo = int(round(hora_entrada))
    umbral = abs(umbral_caida)
    hold_bars_int = max(1, min(24, int(round(hold_bars))))

    hora_arr = ind["hora"].values
    dia_arr = ind["dia_semana"].values
    ret_prev = ind["ret_dia_anterior_pct"]

    hour_match = hora_arr == hora_objetivo
    weekday_match = np.isin(dia_arr, list(dias_validos))
    cond_dia_previo = (ret_prev >= -umbral).values
    dato_valido = ret_prev.notna().values

    entry_cond = hour_match & weekday_match & cond_dia_previo & dato_valido

    n = len(df)
    close = df["close"].values
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            stop_hit = close[i] <= entry_price * (1.0 - stop_pct / 100.0)
            hold_done = bars_in_trade >= hold_bars_int
            if stop_hit or hold_done:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                bars_in_trade = 0
            continue

        if entry_cond[i]:
            entries[i] = True
            in_position = True
            entry_price = close[i]
            bars_in_trade = 0

    return pd.Series(entries, index=df.index), pd.Series(exits, index=df.index)