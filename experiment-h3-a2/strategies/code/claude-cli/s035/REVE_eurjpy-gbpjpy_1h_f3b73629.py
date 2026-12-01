import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_win": (8, 72, "int"),      # ventana (en barras de 1h) del retorno acumulado y de la media/desv. del spread
    "z_ent": (1.0, 3.5, "float"),  # umbral de z-score para abrir el spread
    "z_sal": (0.1, 1.5, "float"),  # umbral de z-score para cerrar el spread (reversión al centro)
    "hold_max": (10, 150, "int"),  # nº máximo de barras en posición antes de cerrar por tiempo
    "hora_ini": (4, 14, "int"),    # hora UTC de inicio de la franja de operativa válida para entrar
}

_DURACION_FRANJA = 10  # horas de operativa a partir de hora_ini (franja europea + solape US), fija, no libre


def _franja_horaria(index, hora_ini):
    hora_fin = (hora_ini + _DURACION_FRANJA) % 24
    h = index.hour
    if hora_ini < hora_fin:
        return (h >= hora_ini) & (h < hora_fin)
    else:
        return (h >= hora_ini) | (h < hora_fin)


def indicators(df_a, df_b, n_win, z_ent, z_sal, hold_max, hora_ini):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    # retorno logarítmico acumulado sobre una ventana móvil de n_win barras (solo pasado)
    ret_cum_a = log_a - log_a.shift(n_win)
    ret_cum_b = log_b - log_b.shift(n_win)

    spread = ret_cum_a - ret_cum_b

    spread_mean = spread.rolling(window=n_win, min_periods=n_win).mean()
    spread_std = spread.rolling(window=n_win, min_periods=n_win).std(ddof=0)
    spread_std_safe = spread_std.replace(0.0, np.nan)

    zscore = (spread - spread_mean) / spread_std_safe

    en_horario = pd.Series(
        _franja_horaria(df_a.index, hora_ini), index=df_a.index
    )

    out = pd.DataFrame(
        {
            "ret_cum_a": ret_cum_a,
            "ret_cum_b": ret_cum_b,
            "spread": spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "zscore": zscore,
            "en_horario": en_horario,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, n_win, z_ent, z_sal, hold_max, hora_ini):
    ind = indicators(df_a, df_b, n_win, z_ent, z_sal, hold_max, hora_ini)
    z = ind["zscore"]
    en_horario = ind["en_horario"]

    idx = df_a.index
    n = len(idx)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    z_vals = z.to_numpy()
    horario_vals = en_horario.to_numpy()

    position = 0  # 0 = plano, 1 = largo spread (compra A / vende B), -1 = corto spread
    bars_held = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if position == 0:
            if horario_vals[i] and zi < -z_ent:
                entradas_largo[i] = True
                position = 1
                bars_held = 0
            elif horario_vals[i] and zi > z_ent:
                entradas_corto[i] = True
                position = -1
                bars_held = 0

        elif position == 1:
            bars_held += 1
            if abs(zi) < z_sal or bars_held >= hold_max:
                salidas_largo[i] = True
                position = 0
                bars_held = 0

        elif position == -1:
            bars_held += 1
            if abs(zi) < z_sal or bars_held >= hold_max:
                salidas_corto[i] = True
                position = 0
                bars_held = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto