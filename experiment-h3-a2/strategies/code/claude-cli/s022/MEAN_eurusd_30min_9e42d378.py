import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (0.5, 3.0, "float"),      # umbral de magnitud del retorno de la barra de fixing, en desviaciones típicas
    "n": (10, 60, "int"),          # nº de barras de 30min usadas para estimar la volatilidad de referencia
    "h": (2, 6, "int"),            # barras (de 30min) mantenidas tras la entrada como salida por tiempo
    "tp": (0.5, 3.0, "float"),     # toma de beneficio, en múltiplos de la misma desviación típica
}


def indicators(df, k, n, h, tp):
    # Retorno barra a barra (close-to-close) usado para estimar volatilidad de referencia.
    ret = df["close"].pct_change()

    # Volatilidad causal: desviación típica de los últimos n retornos, conocida ANTES de la
    # barra actual (shift(1) evita usar el propio retorno de la barra en su umbral).
    vol_ref = ret.rolling(window=n, min_periods=n).std().shift(1)

    # Retorno propio de cada barra (open->close): mide el desplazamiento intra-barra
    # causado por el flujo de rebalanceo forzado hacia el fixing.
    bar_return = (df["close"] - df["open"]) / df["open"]

    # Barra que cubre el fixing WMR de las 16:00 hora de Londres: se asume que el índice
    # está en esa referencia horaria y que el timestamp marca la APERTURA de la barra,
    # de modo que la barra 15:30-16:00 es la que empuja el precio hacia el fixing.
    is_fix_bar = (df.index.hour == 15) & (df.index.minute == 30)

    zscore = bar_return / vol_ref

    out = pd.DataFrame(index=df.index)
    out["bar_return"] = bar_return
    out["vol_ref"] = vol_ref
    out["zscore"] = zscore
    out["is_fix_bar"] = is_fix_bar.astype(float)
    return out


def generate_signals(df, k, n, h, tp):
    ind = indicators(df, k, n, h, tp)
    bar_return = ind["bar_return"]
    vol_ref = ind["vol_ref"]
    is_fix_bar = ind["is_fix_bar"].astype(bool)

    # Candidata a entrada: barra del fixing, con retorno negativo (venta forzada) cuya
    # magnitud supera k veces la volatilidad típica reciente (conocida antes de esta barra).
    entry_condition = (
        is_fix_bar
        & vol_ref.notna()
        & (bar_return < 0)
        & (bar_return.abs() > (k * vol_ref))
    )

    n_bars = len(df)
    close = df["close"].to_numpy()
    entry_mask = entry_condition.to_numpy()
    vol_arr = vol_ref.to_numpy()

    entries_arr = np.zeros(n_bars, dtype=bool)
    exits_arr = np.zeros(n_bars, dtype=bool)

    in_position = False
    entry_pos = -1
    entry_price = np.nan
    entry_vol = np.nan

    for i in range(n_bars):
        if not in_position:
            if entry_mask[i]:
                entries_arr[i] = True
                in_position = True
                entry_pos = i
                entry_price = close[i]
                entry_vol = vol_arr[i]
        else:
            bars_held = i - entry_pos
            cum_return = (close[i] - entry_price) / entry_price
            tp_hit = (not np.isnan(entry_vol)) and (cum_return > tp * entry_vol)
            time_hit = bars_held >= h

            if tp_hit or time_hit:
                exits_arr[i] = True
                in_position = False
                entry_pos = -1
                entry_price = np.nan
                entry_vol = np.nan

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits