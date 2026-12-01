import numpy as np
import pandas as pd

PARAM_SPACE = {
    "w": (20, 80, "int"),
    "z": (0.2, 2.5, "float"),
    "v_mult": (0.8, 3.0, "float"),
    "m": (0.5, 4.0, "float"),
    "s": (0.5, 4.0, "float"),
}


def _london_open_stats(df, w):
    """
    Para cada barra horaria calcula, usando solo información ya cerrada,
    los valores del "desplazamiento de Londres" (barra 07:00-08:00 UTC)
    disponibles en el momento de abrir la barra de las 08:00 UTC:

      - D_today  : log(close/open) de la barra 07:00 que acaba de cerrar.
      - V_today  : volumen de tics de esa misma barra 07:00.
      - sigma    : desviación típica de D sobre las w apariciones previas
                   de la barra 07:00 (sin incluir la de hoy).
      - med_V    : mediana del volumen sobre esas mismas w apariciones previas.

    Estas cuatro series continuas quedan alineadas en el índice de la barra
    de las 08:00 UTC (la barra siguiente a la de las 07:00), que es el
    único momento del día en que se evalúa la entrada.
    """
    idx = df.index
    hour = idx.hour

    is_lon = hour == 7
    D_all = np.log(df["close"] / df["open"])

    # Subserie de solo las apariciones de la barra 07:00 UTC, en orden temporal.
    sub_D = D_all[is_lon]
    sub_V = df["volume"][is_lon]

    # sigma / med_V usan exclusivamente las w apariciones ANTERIORES a la de hoy:
    # shift(1) sobre la subserie mueve cada valor una aparición hacia adelante,
    # de modo que el rolling(w) que sigue nunca incluye el valor del propio día.
    sigma_sub = sub_D.shift(1).rolling(w, min_periods=w).std()
    medV_sub = sub_V.shift(1).rolling(w, min_periods=w).median()

    # Colocamos las cuatro series (valor de hoy + estadísticos históricos)
    # en el índice completo, únicamente en las filas 07:00 UTC...
    D_today_full = pd.Series(np.nan, index=idx)
    V_today_full = pd.Series(np.nan, index=idx)
    sigma_full = pd.Series(np.nan, index=idx)
    medV_full = pd.Series(np.nan, index=idx)

    D_today_full.loc[sub_D.index] = sub_D.values
    V_today_full.loc[sub_V.index] = sub_V.values
    sigma_full.loc[sigma_sub.index] = sigma_sub.values
    medV_full.loc[medV_sub.index] = medV_sub.values

    # ...y las desplazamos UNA posición de barra hacia adelante para que
    # aparezcan disponibles justo en la barra siguiente (08:00 UTC), que es
    # cuando la barra de las 07:00 ya está completamente cerrada.
    D_today_full = D_today_full.shift(1)
    V_today_full = V_today_full.shift(1)
    sigma_full = sigma_full.shift(1)
    medV_full = medV_full.shift(1)

    return D_today_full, V_today_full, sigma_full, medV_full


def indicators(df, w, z, v_mult, m, s):
    D_today, V_today, sigma, med_V = _london_open_stats(df, w)

    out = pd.DataFrame(index=df.index)
    out["D_today"] = D_today
    out["V_today"] = V_today
    out["sigma"] = sigma
    out["med_V"] = med_V
    out["z_threshold"] = z * sigma
    out["v_threshold"] = v_mult * med_V
    # m y s no cambian estos valores continuos (solo afectan a la lógica de
    # salida en generate_signals), se declaran igualmente para cumplir el
    # contrato de parámetros.
    return out


def generate_signals(df, w, z, v_mult, m, s):
    idx = df.index
    hour = idx.hour
    n = len(df)

    D_today, V_today, sigma, med_V = _london_open_stats(df, w)

    valid = sigma.notna() & med_V.notna() & D_today.notna() & V_today.notna()
    entry_condition = (
        (hour == 8)
        & valid
        & (D_today > z * sigma)
        & (V_today > v_mult * med_V)
    )

    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    close = df["close"].to_numpy()
    open_ = df["open"].to_numpy()
    hours = hour.to_numpy()
    days = idx.normalize()
    entry_cond_arr = entry_condition.to_numpy()
    sigma_arr = sigma.to_numpy()

    in_position = False
    entry_price = 0.0
    entry_sigma = 0.0
    entry_day = None

    for i in range(n):
        if not in_position:
            if entry_cond_arr[i]:
                in_position = True
                entry_price = open_[i]
                entry_sigma = sigma_arr[i]
                entry_day = days[i]
                entries.iloc[i] = True
        else:
            cum_ret = np.log(close[i] / entry_price) if entry_price > 0 else 0.0
            hit_target = cum_ret >= m * entry_sigma if entry_sigma > 0 else False
            hit_stop = cum_ret <= -s * entry_sigma if entry_sigma > 0 else False
            time_out = hours[i] >= 16
            day_break = days[i] != entry_day

            if hit_target or hit_stop or time_out or day_break:
                exits.iloc[i] = True
                in_position = False

    # Si al final de los datos queda una posición abierta, se fuerza el cierre
    # en la última barra disponible (no se deja una operación sin salida).
    if in_position and n > 0:
        exits.iloc[n - 1] = True

    return entries, exits