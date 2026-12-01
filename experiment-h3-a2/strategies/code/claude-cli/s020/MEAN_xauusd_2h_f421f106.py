import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_largo": (20, 100, "int"),
    "n_retro": (5, 30, "int"),
    "k_caida": (0.5, 3.0, "float"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, n_largo, n_retro, k_caida, hold_max):
    close = df["close"]
    high = df["high"]

    # Filtro estructural: media móvil larga sobre cierres cerrados (incluye la barra actual)
    M = close.rolling(n_largo, min_periods=n_largo).mean()

    # Ventana corta de referencia: SOLO barras cerradas ANTERIORES a la barra actual
    prior_close = close.shift(1)
    prior_high = high.shift(1)

    roll_min_close = prior_close.rolling(n_retro, min_periods=n_retro).min()
    roll_max_close = prior_close.rolling(n_retro, min_periods=n_retro).max()
    roll_max_high = prior_high.rolling(n_retro, min_periods=n_retro).max()

    # Volatilidad de retornos sobre la misma ventana previa (nada de la barra actual)
    returns = close.pct_change()
    prior_returns = returns.shift(1)
    roll_std_returns = prior_returns.rolling(n_retro, min_periods=n_retro).std()

    # Caída relativa desde el máximo de cierres de la ventana corta hasta el cierre actual
    drawdown_pct = (roll_max_close - close) / roll_max_close
    umbral_caida = k_caida * roll_std_returns

    out = pd.DataFrame(index=df.index)
    out["M"] = M
    out["roll_min_close"] = roll_min_close
    out["roll_max_close"] = roll_max_close
    out["roll_max_high"] = roll_max_high
    out["roll_std_returns"] = roll_std_returns
    out["drawdown_pct"] = drawdown_pct
    out["umbral_caida"] = umbral_caida
    return out


def generate_signals(df, n_largo, n_retro, k_caida, hold_max):
    close = df["close"]
    ind = indicators(df, n_largo, n_retro, k_caida, hold_max)

    M = ind["M"]
    roll_min_close = ind["roll_min_close"]
    roll_max_high = ind["roll_max_high"]
    drawdown_pct = ind["drawdown_pct"]
    umbral_caida = ind["umbral_caida"]

    cond_tendencia = close > M
    cond_minimo_local = close < roll_min_close
    cond_profundidad = drawdown_pct >= umbral_caida

    raw_entry = (cond_tendencia & cond_minimo_local & cond_profundidad).fillna(False).to_numpy()
    close_arr = close.to_numpy()
    M_arr = M.to_numpy()
    roll_max_high_arr = roll_max_high.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0
    exit_level = np.nan

    for i in range(n):
        if not in_position:
            if raw_entry[i]:
                entries[i] = True
                in_position = True
                bars_in_trade = 0
                exit_level = roll_max_high_arr[i]
        else:
            bars_in_trade += 1

            c = close_arr[i]
            m = M_arr[i]

            cond_recupera = (not np.isnan(exit_level)) and (c > exit_level)
            cond_pierde_tendencia = (not np.isnan(m)) and (c < m)
            cond_tiempo = bars_in_trade >= hold_max

            if cond_recupera or cond_pierde_tendencia or cond_tiempo:
                exits[i] = True
                in_position = False
                exit_level = np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits