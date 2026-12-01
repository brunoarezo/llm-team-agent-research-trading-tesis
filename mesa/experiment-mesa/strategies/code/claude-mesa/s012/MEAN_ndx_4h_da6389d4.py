import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_sigma": (0.5, 2.0, "float"),
    "n_dias": (10, 80, "int"),
}


def indicators(df, k_sigma, n_dias):
    idx = df.index
    hours = idx.hour
    dates = idx.normalize()

    close = df["close"]

    mask12 = hours == 12
    mask20 = hours == 20

    close12 = close[mask12].copy()
    close12.index = dates[mask12]

    close20 = close[mask20].copy()
    close20.index = dates[mask20]

    # un valor por fecha (debería ya ser único en datos 4h, pero por seguridad)
    close12 = close12[~close12.index.duplicated(keep="last")].sort_index()
    close20 = close20[~close20.index.duplicated(keep="last")].sort_index()

    daily = pd.DataFrame({"close12": close12, "close20": close20}).sort_index()

    # R_d: retorno del contado del dia, materializado al cierre de la propia
    # barra de las 20:00 (sin dato futuro, usa solo info de la jornada d)
    R = daily["close20"] / daily["close12"] - 1.0

    # s_d: desviacion tipica de R sobre las n_dias jornadas ANTERIORES a d,
    # excluyendo d (shift(1) antes del rolling garantiza que no se mira el
    # propio dia)
    s = R.shift(1).rolling(window=n_dias, min_periods=n_dias).std()

    threshold = -k_sigma * s

    date_to_R = R.to_dict()
    date_to_s = s.to_dict()
    date_to_thr = threshold.to_dict()

    R_bar = pd.Series(np.nan, index=idx)
    s_bar = pd.Series(np.nan, index=idx)
    thr_bar = pd.Series(np.nan, index=idx)

    bar_dates = dates[mask20]
    R_bar.loc[mask20] = [date_to_R.get(d, np.nan) for d in bar_dates]
    s_bar.loc[mask20] = [date_to_s.get(d, np.nan) for d in bar_dates]
    thr_bar.loc[mask20] = [date_to_thr.get(d, np.nan) for d in bar_dates]

    out = pd.DataFrame(
        {
            "R_d": R_bar,
            "s_d": s_bar,
            "threshold": thr_bar,
        },
        index=idx,
    )
    return out


def generate_signals(df, k_sigma, n_dias):
    ind = indicators(df, k_sigma, n_dias)
    hours = df.index.hour
    n = len(df)

    cond = (ind["s_d"] > 0) & (ind["R_d"] < ind["threshold"])
    cond = cond.fillna(False).to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    i = 0
    while i < n:
        if not in_position and cond[i]:
            entries[i] = True
            in_position = True

            # tenencia fija: cinco barras despues de la entrada (20:00 d ->
            # 00:00 d+1 -> 04:00 -> 08:00 -> 12:00 -> 16:00 d+1).
            target = i + 5

            # la barra de las 00:00 no se opera; si el calculo posicional
            # cae en una barra de las 00:00 (festivo/hueco de datos) se
            # avanza a la primera barra operable posterior
            while target < n and hours[target] == 0:
                target += 1

            if target >= n:
                target = n - 1

            exits[target] = True
            in_position = False
            i = target

        i += 1

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits