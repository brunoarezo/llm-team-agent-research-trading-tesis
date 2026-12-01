import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rv": (5, 30, "int"),
    "n_pico": (15, 60, "int"),
    "percentil_alto": (0.70, 0.95, "float"),
    "caida_ratio": (0.40, 0.85, "float"),
    "hold_bars": (5, 40, "int"),
}


def indicators(df, n_rv, n_pico, percentil_alto, caida_ratio, hold_bars):
    close = df["close"]
    log_ret = np.log(close / close.shift(1))

    rv = log_ret.rolling(window=n_rv).std()

    # Percentil histórico (500 barras) del valor actual de rv, sin usar el futuro
    rv_percentil = rv.rolling(window=500, min_periods=n_rv * 2).apply(
        lambda x: (x < x[-1]).mean(), raw=True
    )

    # Pico de rv en las últimas n_pico barras (incluye la barra actual, ya cerrada)
    pico_rv = rv.rolling(window=n_pico).max()

    # Percentil del pico: máximo del percentil de rv dentro de la ventana de pico
    pico_percentil = rv_percentil.rolling(window=n_pico).max()

    caida_actual = rv / pico_rv

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["rv"] = rv
    out["rv_percentil"] = rv_percentil
    out["pico_rv"] = pico_rv
    out["pico_percentil"] = pico_percentil
    out["caida_actual"] = caida_actual
    return out


def generate_signals(df, n_rv, n_pico, percentil_alto, caida_ratio, hold_bars):
    ind = indicators(df, n_rv, n_pico, percentil_alto, caida_ratio, hold_bars)

    rv = ind["rv"]
    pico_rv = ind["pico_rv"]
    pico_percentil = ind["pico_percentil"]
    caida_actual = ind["caida_actual"]

    condicion_pico_alto = pico_percentil >= percentil_alto
    condicion_caida = caida_actual <= caida_ratio

    raw_entry = condicion_pico_alto & condicion_caida
    raw_entry = raw_entry.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0
    nivel_pico_activo = np.nan

    rv_vals = rv.values
    pico_vals = pico_rv.values
    entry_vals = raw_entry.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            rv_actual = rv_vals[i]
            expansion_reanudada = (
                not np.isnan(rv_actual)
                and not np.isnan(nivel_pico_activo)
                and rv_actual >= nivel_pico_activo
            )
            if bars_in_trade >= hold_bars or expansion_reanudada:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
                nivel_pico_activo = np.nan
        else:
            if entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_trade = 0
                nivel_pico_activo = pico_vals[i]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits