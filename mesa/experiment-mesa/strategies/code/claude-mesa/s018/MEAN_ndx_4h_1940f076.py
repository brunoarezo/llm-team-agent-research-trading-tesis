import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "w_dn": (3, 15, "int"),
    "k_conc": (0.5, 1.3, "float"),
    "theta": (0.3, 1.0, "float"),
}


def indicators(df, w_dn, k_conc, theta):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # retorno log de barra
    r = np.log(close / close.shift(1))

    # sigma_bar: desviacion tipica de los retornos log de las 60 barras que terminan en la actual
    sigma_bar = r.rolling(60).std()

    # ATR20: media de (high-low) de las 20 barras que terminan en la barra ANTERIOR
    tr = high - low
    atr20 = tr.rolling(20).mean().shift(1)

    # S: descenso de las ultimas w_dn barras (positivo si hay caida)
    S = -np.log(close / close.shift(w_dn))

    # D: hueco de aire de la peor barra en las ultimas w_dn barras, actual incluida
    D = -r.rolling(w_dn).min()

    # umbral de descenso material, mismas unidades que S
    threshold_S = 1.2 * sigma_bar * np.sqrt(w_dn)

    # cociente adimensional de concentracion
    with np.errstate(divide="ignore", invalid="ignore"):
        D_over_S = D / S

    out = pd.DataFrame(
        {
            "r_bar": r,
            "sigma_bar": sigma_bar,
            "atr20": atr20,
            "S": S,
            "D": D,
            "threshold_S": threshold_S,
            "D_over_S": D_over_S,
            "k_conc_level": pd.Series(k_conc, index=df.index),
            "theta_level": pd.Series(theta, index=df.index),
        },
        index=df.index,
    )
    return out


def generate_signals(df, w_dn, k_conc, theta):
    ind = indicators(df, w_dn, k_conc, theta)

    close_vals = df["close"].values
    S = ind["S"].values
    D = ind["D"].values
    atr20 = ind["atr20"].values
    threshold_S = ind["threshold_S"].values

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    try:
        hours = df.index.hour
    except AttributeError:
        hours = np.full(n, -1)

    max_hold = 2 * w_dn

    in_position = False
    E = None
    ATR20_E = None
    D_E = None
    entry_i = None
    pending_exit_i = None

    for i in range(n):
        # salida forzada pospuesta por caer en barra de las 00:00
        if pending_exit_i is not None and i == pending_exit_i:
            exits.iloc[i] = True
            in_position = False
            E = None
            ATR20_E = None
            D_E = None
            entry_i = None
            pending_exit_i = None
            continue

        if in_position:
            cond_a = close_vals[i] >= E * math.exp(theta * D_E)
            cond_b = close_vals[i] <= E - 2.0 * ATR20_E
            bars_elapsed = i - entry_i
            cond_c = bars_elapsed >= max_hold

            if cond_a or cond_b or cond_c:
                if hours[i] == 0:
                    if i + 1 < n:
                        pending_exit_i = i + 1
                    else:
                        # no hay barra siguiente disponible: forzar salida ahora
                        exits.iloc[i] = True
                        in_position = False
                        E = None
                        ATR20_E = None
                        D_E = None
                        entry_i = None
                else:
                    exits.iloc[i] = True
                    in_position = False
                    E = None
                    ATR20_E = None
                    D_E = None
                    entry_i = None
            continue

        # no hay posicion abierta: evaluar entrada
        s_val = S[i]
        d_val = D[i]
        th_val = threshold_S[i]
        a_val = atr20[i]

        if np.isnan(s_val) or np.isnan(d_val) or np.isnan(th_val) or np.isnan(a_val):
            continue

        if hours[i] == 0:
            # senal nacida en la barra de las 00:00 se descarta, no se traslada
            continue

        if s_val <= 0:
            continue

        cond1 = s_val >= th_val
        cond2 = (d_val / s_val) >= k_conc

        if cond1 and cond2:
            entries.iloc[i] = True
            in_position = True
            E = close_vals[i]
            ATR20_E = a_val
            D_E = d_val
            entry_i = i

    return entries, exits