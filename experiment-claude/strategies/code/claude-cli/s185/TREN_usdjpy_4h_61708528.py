import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_alto": (10, 50, "int"),
    "n_bajo": (5, 30, "int"),
    "n_vol": (5, 30, "int"),
    "n_vol_largo": (30, 120, "int"),
    "q_vol": (0.5, 1.5, "float"),
}


def indicators(df, n_alto, n_bajo, n_vol, n_vol_largo, q_vol):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Canal Donchian de entrada: máximo de las n_alto barras ANTERIORES
    # (shift(1) excluye la barra actual del cálculo del rolling).
    donchian_high = high.rolling(window=n_alto, min_periods=n_alto).max().shift(1)

    # Canal Donchian de salida (más corto): mínimo de las n_bajo barras ANTERIORES.
    donchian_low = low.rolling(window=n_bajo, min_periods=n_bajo).min().shift(1)

    # Retornos logarítmicos y volatilidad realizada de las n_vol barras ANTERIORES.
    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(window=n_vol, min_periods=n_vol).std()
    realized_vol_prev = realized_vol.shift(1)

    # Mediana de esa volatilidad realizada sobre las n_vol_largo barras previas
    # (régimen de volatilidad "normal"), también rezagada una barra.
    vol_median_largo = (
        realized_vol.rolling(window=n_vol_largo, min_periods=n_vol_largo)
        .median()
        .shift(1)
    )

    umbral_vol = q_vol * vol_median_largo

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low"] = donchian_low
    out["realized_vol"] = realized_vol_prev
    out["vol_median_largo"] = vol_median_largo
    out["umbral_vol"] = umbral_vol
    return out


def generate_signals(df, n_alto, n_bajo, n_vol, n_vol_largo, q_vol):
    ind = indicators(
        df,
        n_alto=n_alto,
        n_bajo=n_bajo,
        n_vol=n_vol,
        n_vol_largo=n_vol_largo,
        q_vol=q_vol,
    )
    close = df["close"]

    ruptura_alcista = close > ind["donchian_high"]
    regimen_baja_vol = ind["realized_vol"] < ind["umbral_vol"]

    entries = (ruptura_alcista & regimen_baja_vol).fillna(False)
    exits = (close < ind["donchian_low"]).fillna(False)

    return entries, exits