import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (10, 100, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.0, 1.0, "float"),
    "dispersion_mult": (1.0, 4.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, lookback, entry_z, exit_z, dispersion_mult, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    # Retornos log barra a barra de cada pata (sin usar información futura).
    ret_a = np.log(close_a / close_a.shift(1))
    ret_b = np.log(close_b / close_b.shift(1))
    diff = ret_a - ret_b

    # Retorno acumulado del diferencial SOLO dentro de la ventana corta
    # (no ancla a una media de meses, se recalcula con cada bloque de
    # 'lookback' barras -> irrelevante la deriva de largo plazo).
    spread = diff.rolling(window=lookback, min_periods=lookback).sum()

    # Media y desviación del propio spread, también con ventana corta.
    spread_mean = spread.rolling(window=lookback, min_periods=lookback).mean()
    spread_std = spread.rolling(window=lookback, min_periods=lookback).std(ddof=0)
    zscore = (spread - spread_mean) / spread_std.replace(0.0, np.nan)

    # Rango de la barra actual normalizado por precio (en % , no en USD
    # crudos) para poder comparar de forma justa el rango de xauusd frente
    # al de xagusd pese a que cotizan a niveles de precio muy distintos.
    range_a_pct = (df_a["high"] - df_a["low"]) / df_a["close"]
    range_b_pct = (df_b["high"] - df_b["low"]) / df_b["close"]
    range_ratio = range_b_pct / range_a_pct.replace(0.0, np.nan)

    out = pd.DataFrame(
        {
            "ret_a": ret_a,
            "ret_b": ret_b,
            "diff": diff,
            "spread": spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "zscore": zscore,
            "range_a_pct": range_a_pct,
            "range_b_pct": range_b_pct,
            "range_ratio": range_ratio,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, lookback, entry_z, exit_z, dispersion_mult, hold_max):
    ind = indicators(df_a, df_b, lookback, entry_z, exit_z, dispersion_mult, hold_max)
    idx = ind.index
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    zscore = ind["zscore"].to_numpy()
    range_ratio = ind["range_ratio"].to_numpy()

    position = 0   # 0 = plano, 1 = largo spread (largo A / corto B), -1 = corto spread
    bars_held = 0

    for i in range(n):
        z = zscore[i]
        rr = range_ratio[i]

        if np.isnan(z) or np.isnan(rr):
            continue

        # La dislocación viene de la pata ilíquida (plata) moviéndose mucho
        # más que el oro en la barra actual.
        dislocated = rr > dispersion_mult

        if position == 0:
            if z <= -entry_z and dislocated:
                entries_long.iloc[i] = True
                position = 1
                bars_held = 0
            elif z >= entry_z and dislocated:
                entries_short.iloc[i] = True
                position = -1
                bars_held = 0

        elif position == 1:
            bars_held += 1
            if z >= -exit_z or bars_held >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_held = 0

        elif position == -1:
            bars_held += 1
            if z <= exit_z or bars_held >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_held = 0

    return entries_long, exits_long, entries_short, exits_short