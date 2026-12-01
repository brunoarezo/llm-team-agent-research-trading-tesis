import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_media": (120, 360, "int"),   # SMA de S: base ~240 barras (~8 semanas en 4h)
    "lookback_mom": (20, 100, "int"),     # comparación S vs S[t-lookback_mom]: base ~60 barras
    "pendiente_periodo": (5, 40, "int"),  # barras atrás para medir pendiente de la SMA de S
    "stop_mult": (1.0, 4.0, "float"),     # multiplicador de desviación típica para el stop
    "consec_closes": (1, 5, "int"),       # cierres consecutivos en contra requeridos para salir
}


def indicators(df_a, df_b, ventana_media, lookback_mom, pendiente_periodo, stop_mult, consec_closes):
    idx = df_a.index.intersection(df_b.index).sort_values()
    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)

    S = np.log(close_a) - np.log(close_b)
    sma = S.rolling(window=ventana_media, min_periods=ventana_media).mean()
    std = S.rolling(window=ventana_media, min_periods=ventana_media).std()
    s_lag = S.shift(lookback_mom)
    mom = S - s_lag
    slope = sma - sma.shift(pendiente_periodo)

    return pd.DataFrame(
        {
            "S": S,
            "sma": sma,
            "std": std,
            "s_lag": s_lag,
            "mom": mom,
            "slope": slope,
        },
        index=idx,
    )


def generate_signals(df_a, df_b, ventana_media, lookback_mom, pendiente_periodo, stop_mult, consec_closes):
    ind = indicators(df_a, df_b, ventana_media, lookback_mom, pendiente_periodo, stop_mult, consec_closes)
    idx = ind.index
    n = len(idx)

    valid = ind["sma"].notna() & ind["std"].notna() & ind["s_lag"].notna() & ind["slope"].notna()

    barato = (ind["S"] > ind["sma"]) & (ind["S"] > ind["s_lag"]) & (ind["slope"] > 0) & valid
    caro = (ind["S"] < ind["sma"]) & (ind["S"] < ind["s_lag"]) & (ind["slope"] < 0) & valid

    S_v = ind["S"].values
    sma_v = ind["sma"].values
    std_v = ind["std"].values
    s_lag_v = ind["s_lag"].values
    barato_v = barato.values
    caro_v = caro.values
    valid_v = valid.values

    el = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    pos = 0  # 0 = plano, 1 = largo spread (Brent-WTI), -1 = corto spread
    entry_price = np.nan
    streak = 0
    prev_barato = False
    prev_caro = False

    for i in range(n):
        if not valid_v[i]:
            prev_barato = False
            prev_caro = False
            continue

        s = S_v[i]
        b_now = bool(barato_v[i])
        c_now = bool(caro_v[i])

        if pos == 0:
            if b_now and not prev_barato:
                el[i] = True
                pos = 1
                entry_price = s
                streak = 0
            elif c_now and not prev_caro:
                ec[i] = True
                pos = -1
                entry_price = s
                streak = 0

        elif pos == 1:
            cond_media = s < sma_v[i]
            cond_mom = s < s_lag_v[i]
            streak = streak + 1 if cond_mom else 0
            cond_stop = s < entry_price - stop_mult * std_v[i]
            if cond_media or streak >= consec_closes or cond_stop:
                sl[i] = True
                pos = 0
                entry_price = np.nan
                streak = 0

        elif pos == -1:
            cond_media = s > sma_v[i]
            cond_mom = s > s_lag_v[i]
            streak = streak + 1 if cond_mom else 0
            cond_stop = s > entry_price + stop_mult * std_v[i]
            if cond_media or streak >= consec_closes or cond_stop:
                sc[i] = True
                pos = 0
                entry_price = np.nan
                streak = 0

        prev_barato = b_now
        prev_caro = c_now

    entradas_largo = pd.Series(el, index=idx)
    salidas_largo = pd.Series(sl, index=idx)
    entradas_corto = pd.Series(ec, index=idx)
    salidas_corto = pd.Series(sc, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto