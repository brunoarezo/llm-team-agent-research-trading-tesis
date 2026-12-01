import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (17, 23, "int"),
    "n_calma": (2, 12, "int"),
    "umbral_calma": (0.5, 3.0, "float"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, hora_entrada, n_calma, umbral_calma, hold_bars):
    n_calma = int(n_calma)

    close = df["close"]
    low = df["low"]

    # Retorno acumulado de las últimas n_calma barras cerradas (usa el close
    # actual y el close de n_calma barras atrás: nada futuro).
    retorno_n = close.pct_change(n_calma)
    retorno_n_abs = retorno_n.abs()

    # Volatilidad de referencia: desviación típica de ese mismo retorno de
    # n_calma barras sobre las últimas 100 observaciones ya cerradas
    # (misma escala que retorno_n, para que el umbral tenga sentido).
    vol_n = retorno_n.rolling(100).std()
    umbral_dinamico = umbral_calma * vol_n

    # Mínimo de las n_calma barras PREVIAS a la barra actual (shift(1) para
    # excluir la barra en curso, que sería la barra de entrada).
    min_low_prev = low.rolling(n_calma).min().shift(1)

    hora = pd.Series(df.index.hour, index=df.index, dtype=float)

    out = pd.DataFrame(
        {
            "retorno_n": retorno_n,
            "retorno_n_abs": retorno_n_abs,
            "vol_n": vol_n,
            "umbral_dinamico": umbral_dinamico,
            "min_low_prev": min_low_prev,
            "hora": hora,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_entrada, n_calma, umbral_calma, hold_bars):
    hora_entrada = int(hora_entrada)
    n_calma = int(n_calma)
    hold_bars = int(hold_bars)

    ind = indicators(df, hora_entrada, n_calma, umbral_calma, hold_bars)

    hora = ind["hora"].to_numpy()
    retorno_abs = ind["retorno_n_abs"].to_numpy()
    umbral_din = ind["umbral_dinamico"].to_numpy()
    min_low_prev = ind["min_low_prev"].to_numpy()
    close_vals = df["close"].to_numpy()

    n = len(df)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    en_posicion = False
    barras_en_posicion = 0
    nivel_stop = np.nan

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            precio_actual = close_vals[i]

            stop_activado = (not np.isnan(nivel_stop)) and (precio_actual < nivel_stop)
            tiempo_cumplido = barras_en_posicion >= hold_bars

            if stop_activado or tiempo_cumplido:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
                nivel_stop = np.nan
        else:
            es_hora_entrada = hora[i] == hora_entrada

            r_abs = retorno_abs[i]
            u_din = umbral_din[i]
            condicion_calma = (
                not np.isnan(r_abs) and not np.isnan(u_din) and r_abs < u_din
            )

            stop_candidato = min_low_prev[i]
            stop_valido = not np.isnan(stop_candidato)

            if es_hora_entrada and condicion_calma and stop_valido:
                entries_arr[i] = True
                en_posicion = True
                barras_en_posicion = 0
                nivel_stop = stop_candidato

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits