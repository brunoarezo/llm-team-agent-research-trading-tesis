import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_trend": (20, 150, "int"),
    "eff_min": (0.05, 0.6, "float"),
    "n_pull": (5, 40, "int"),
    "pull_atr": (0.2, 2.5, "float"),
    "k_atr": (0.5, 4.0, "float"),
}


def indicators(df, n_trend, eff_min, n_pull, pull_atr, k_atr):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    # Eficiencia direccional (Kaufman efficiency ratio):
    # recorrido neto sobre una ventana / camino total recorrido en esa ventana.
    # Alta y positiva solo si el movimiento es persistente (ejecución
    # institucional troceada), no ruido de ida y vuelta.
    net_move = close - close.shift(n_trend)
    path_len = close.diff().abs().rolling(n_trend, min_periods=n_trend).sum()
    eff = net_move / path_len.replace(0.0, np.nan)

    # True range / ATR clásico, solo con datos ya cerrados.
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_pull, min_periods=n_pull).mean()

    # Centro reciente del precio y bandas simétricas alrededor de él.
    sma_pull = close.rolling(n_pull, min_periods=n_pull).mean()
    lower_band = sma_pull - pull_atr * atr
    upper_band = sma_pull + pull_atr * atr

    out = pd.DataFrame(
        {
            "eff": eff,
            "atr": atr,
            "sma_pull": sma_pull,
            "lower_band": lower_band,
            "upper_band": upper_band,
            "true_range": tr,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_trend, eff_min, n_pull, pull_atr, k_atr):
    ind = indicators(df, n_trend, eff_min, n_pull, pull_atr, k_atr)

    close = df["close"]
    open_ = df["open"]
    low = df["low"]

    eff = ind["eff"]
    atr = ind["atr"]
    lower_band = ind["lower_band"]
    upper_band = ind["upper_band"]

    # Condición de entrada: tendencia larga viva (eficiencia alta y positiva),
    # precio retrocedido por debajo de su banda inferior, y la propia barra
    # ya cierra en verde (la caída se detuvo). Todo evaluado con datos
    # disponibles hasta el cierre de la barra actual.
    entry_condition = (
        (eff > eff_min) & (close < lower_band) & (close > open_)
    ).fillna(False)

    exit_band = (close > upper_band).fillna(False)
    exit_trend_dead = (eff < 0).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    stop_level = np.nan

    valid = (~eff.isna()) & (~atr.isna()) & (~lower_band.isna()) & (~upper_band.isna())

    for i in range(n):
        if not valid.iloc[i]:
            continue

        if not in_position:
            if entry_condition.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                # Precio de referencia de entrada: cierre de la barra de
                # confirmación (aprox. a la apertura de la barra siguiente,
                # donde el motor de backtest ejecuta la orden).
                entry_price = close.iloc[i]
                stop_level = entry_price - k_atr * atr.iloc[i]
        else:
            stop_hit = low.iloc[i] <= stop_level
            if exit_band.iloc[i] or exit_trend_dead.iloc[i] or stop_hit:
                exits.iloc[i] = True
                in_position = False
                stop_level = np.nan

    return entries, exits