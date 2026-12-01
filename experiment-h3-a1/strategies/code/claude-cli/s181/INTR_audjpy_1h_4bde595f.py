import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 23, "int"),
    "n_sesion": (3, 18, "int"),
    "factor_umbral": (0.1, 2.0, "float"),
    "ventana_vol": (8, 48, "int"),
    "hold_bars": (3, 24, "int"),
}


def indicators(df, hora_entrada, n_sesion, factor_umbral, ventana_vol, hold_bars):
    close = df["close"]

    # Retorno de la sesión americana previa, usando solo barras ya cerradas:
    # última barra de esa sesión (barra justo anterior a la de entrada)
    # frente al cierre n_sesion barras antes de esa última barra.
    us_session_close = close.shift(1)
    us_session_ref = close.shift(1 + n_sesion)
    session_return = us_session_close / us_session_ref - 1.0

    bar_returns = close.pct_change()
    vol = bar_returns.rolling(ventana_vol).std()
    ma = close.rolling(ventana_vol).mean()

    is_entry_hour = (df.index.hour == hora_entrada).astype(float)

    out = pd.DataFrame(
        {
            "session_return": session_return,
            "vol": vol,
            "ma": ma,
            "is_entry_hour": is_entry_hour,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_entrada, n_sesion, factor_umbral, ventana_vol, hold_bars):
    ind = indicators(df, hora_entrada, n_sesion, factor_umbral, ventana_vol, hold_bars)

    close = df["close"].values
    low = df["low"].values

    session_return = ind["session_return"].values
    vol = ind["vol"].values
    ma = ind["ma"].values
    is_entry_hour = ind["is_entry_hour"].values.astype(bool)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    exit_target = -1
    invalidation_level = -np.inf

    for i in range(n):
        if not in_position:
            if is_entry_hour[i] and i >= 2:
                sr = session_return[i]
                v = vol[i]
                m = ma[i]
                if not (np.isnan(sr) or np.isnan(v) or np.isnan(m)):
                    if sr > 0.0 and sr > factor_umbral * v and close[i] > m:
                        entries[i] = True
                        in_position = True
                        invalidation_level = min(low[i - 2], low[i - 1])
                        exit_target = min(i + hold_bars, n - 1)
        else:
            early_exit = close[i] < invalidation_level
            fixed_exit = i >= exit_target
            if early_exit or fixed_exit:
                exits[i] = True
                in_position = False
                exit_target = -1
                invalidation_level = -np.inf

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits