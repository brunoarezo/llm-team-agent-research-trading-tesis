import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_largo": (300, 3000, "int"),
    "z_entrada": (1.0, 3.5, "float"),
    "z_salida": (0.1, 1.5, "float"),
    "hold_max": (10, 300, "int"),
}


def indicators(df_a, df_b, n_largo, z_entrada, z_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    # Log-ratio entre las dos patas del complejo (WTI vs Brent)
    r = np.log(close_a) - np.log(close_b)

    # Ancla lenta: media del cociente sobre una ventana larga (meses), causal
    ancla = r.rolling(window=n_largo, min_periods=n_largo).mean()

    # Desviación instantánea respecto del ancla lenta
    desviacion = r - ancla

    # Normalización por la volatilidad histórica de esa desviación, causal
    desviacion_std = desviacion.rolling(window=n_largo, min_periods=n_largo).std()
    desviacion_std_safe = desviacion_std.replace(0.0, np.nan)
    d_norm = desviacion / desviacion_std_safe

    out = pd.DataFrame(
        {
            "r": r,
            "ancla": ancla,
            "desviacion": desviacion,
            "desviacion_std": desviacion_std,
            "d_norm": d_norm,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, n_largo, z_entrada, z_salida, hold_max):
    ind = indicators(df_a, df_b, n_largo, z_entrada, z_salida, hold_max)
    d_norm = ind["d_norm"]
    d_norm_prev = d_norm.shift(1)

    # Entrada largo spread: dislocación amplia hacia abajo y ampliándose
    entry_long_raw = (d_norm < -z_entrada) & (d_norm < d_norm_prev)
    # Entrada corto spread: dislocación amplia hacia arriba y ampliándose
    entry_short_raw = (d_norm > z_entrada) & (d_norm > d_norm_prev)

    # Salida largo: cruce de vuelta hacia el ancla desde abajo
    exit_long_raw = (d_norm_prev <= -z_salida) & (d_norm > -z_salida)
    # Salida corto: cruce de vuelta hacia el ancla desde arriba
    exit_short_raw = (d_norm_prev >= z_salida) & (d_norm < z_salida)

    entry_long_raw = entry_long_raw.fillna(False)
    entry_short_raw = entry_short_raw.fillna(False)
    exit_long_raw = exit_long_raw.fillna(False)
    exit_short_raw = exit_short_raw.fillna(False)

    idx = ind.index
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    el = entry_long_raw.to_numpy()
    es = entry_short_raw.to_numpy()
    xl = exit_long_raw.to_numpy()
    xs = exit_short_raw.to_numpy()
    valid = d_norm.notna().to_numpy()

    out_el = entries_long.to_numpy()
    out_xl = exits_long.to_numpy()
    out_es = entries_short.to_numpy()
    out_xs = exits_short.to_numpy()

    # Máquina de estados puramente causal: en cada barra solo mira el
    # presente y el estado acumulado hasta ahora (nunca el futuro).
    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_trade = 0

    for i in range(n):
        if not valid[i]:
            continue

        if position == 0:
            if el[i]:
                out_el[i] = True
                position = 1
                bars_in_trade = 0
            elif es[i]:
                out_es[i] = True
                position = -1
                bars_in_trade = 0

        elif position == 1:
            bars_in_trade += 1
            if xl[i] or bars_in_trade >= hold_max:
                out_xl[i] = True
                position = 0
                bars_in_trade = 0

        elif position == -1:
            bars_in_trade += 1
            if xs[i] or bars_in_trade >= hold_max:
                out_xs[i] = True
                position = 0
                bars_in_trade = 0

    entries_long = pd.Series(out_el, index=idx)
    exits_long = pd.Series(out_xl, index=idx)
    entries_short = pd.Series(out_es, index=idx)
    exits_short = pd.Series(out_xs, index=idx)

    return entries_long, exits_long, entries_short, exits_short