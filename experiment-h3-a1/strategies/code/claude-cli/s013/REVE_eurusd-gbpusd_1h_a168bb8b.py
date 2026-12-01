import pandas as pd
import numpy as np

PARAM_SPACE = {
    "M": (20, 80, "int"),           # ventana de retorno acumulado del spread (idea: ~48)
    "L": (400, 1200, "int"),        # ventana de la banda percentil empírica (idea: ~750)
    "p": (5, 20, "int"),            # percentil de banda, en puntos porcentuales (idea: ~10)
    "H": (12, 72, "int"),           # barras máximas en posición (idea: ~36)
    "vol_window": (12, 48, "int"),  # ventana de volatilidad realizada del bloque (idea: ~24)
}


def indicators(df_a, df_b, M, L, p, H, vol_window):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ret_a = np.log(close_a / close_a.shift(1))
    ret_b = np.log(close_b / close_b.shift(1))

    # Spread acumulado de retornos log sobre M barras cerradas, desplazado una barra extra.
    roll_a = ret_a.rolling(window=M).sum()
    roll_b = ret_b.rolling(window=M).sum()
    spread = (roll_a - roll_b).shift(1)

    q_low = p / 100.0
    q_high = 1.0 - p / 100.0
    q_extreme_low = (p / 2.0) / 100.0
    q_extreme_high = 1.0 - (p / 2.0) / 100.0

    lower_band = spread.rolling(window=L).quantile(q_low)
    upper_band = spread.rolling(window=L).quantile(q_high)
    median_band = spread.rolling(window=L).quantile(0.5)
    lower_extreme = spread.rolling(window=L).quantile(q_extreme_low)
    upper_extreme = spread.rolling(window=L).quantile(q_extreme_high)

    # Filtro de régimen: volatilidad realizada conjunta del bloque frente a su mediana.
    vol_a = ret_a.rolling(window=vol_window).std()
    vol_b = ret_b.rolling(window=vol_window).std()
    vol_block = vol_a + vol_b
    vol_median = vol_block.rolling(window=L).median()

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["lower_band"] = lower_band
    out["upper_band"] = upper_band
    out["median_band"] = median_band
    out["lower_extreme"] = lower_extreme
    out["upper_extreme"] = upper_extreme
    out["vol_block"] = vol_block
    out["vol_median"] = vol_median
    return out


def generate_signals(df_a, df_b, M, L, p, H, vol_window):
    ind = indicators(df_a, df_b, M, L, p, H, vol_window)

    spread = ind["spread"].to_numpy()
    lower_band = ind["lower_band"].to_numpy()
    upper_band = ind["upper_band"].to_numpy()
    median_band = ind["median_band"].to_numpy()
    lower_extreme = ind["lower_extreme"].to_numpy()
    upper_extreme = ind["upper_extreme"].to_numpy()
    vol_block = ind["vol_block"].to_numpy()
    vol_median = ind["vol_median"].to_numpy()

    n = len(ind)
    # Arrays nuevos y propios: evita cualquier vista de solo lectura sobre datos de pandas/numpy.
    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    entry_bar = -1

    for i in range(n):
        if (
            np.isnan(spread[i])
            or np.isnan(lower_band[i])
            or np.isnan(upper_band[i])
            or np.isnan(median_band[i])
            or np.isnan(lower_extreme[i])
            or np.isnan(upper_extreme[i])
            or np.isnan(vol_block[i])
            or np.isnan(vol_median[i])
        ):
            continue

        low_vol_regime = vol_block[i] < vol_median[i]

        if position == 0:
            if spread[i] < lower_band[i] and low_vol_regime:
                entries_long[i] = True
                position = 1
                entry_bar = i
            elif spread[i] > upper_band[i] and low_vol_regime:
                entries_short[i] = True
                position = -1
                entry_bar = i

        elif position == 1:
            bars_held = i - entry_bar
            if spread[i] >= median_band[i]:
                exits_long[i] = True
                position = 0
            elif bars_held >= H:
                exits_long[i] = True
                position = 0
            elif spread[i] > upper_extreme[i]:
                exits_long[i] = True
                position = 0

        elif position == -1:
            bars_held = i - entry_bar
            if spread[i] <= median_band[i]:
                exits_short[i] = True
                position = 0
            elif bars_held >= H:
                exits_short[i] = True
                position = 0
            elif spread[i] < lower_extreme[i]:
                exits_short[i] = True
                position = 0

    idx = ind.index
    entradas_largo = pd.Series(entries_long, index=idx)
    salidas_largo = pd.Series(exits_long, index=idx)
    entradas_corto = pd.Series(entries_short, index=idx)
    salidas_corto = pd.Series(exits_short, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto