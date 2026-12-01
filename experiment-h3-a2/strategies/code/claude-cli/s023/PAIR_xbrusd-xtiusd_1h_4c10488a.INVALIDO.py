import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_fast": (5, 30, "int"),
    "n_vol": (60, 200, "int"),
    "entry_z": (0.5, 2.5, "float"),
    "stop_z": (2.5, 5.0, "float"),
    "max_hold": (4, 20, "int"),
}

_K_DIR = 3          # barras para el filtro de misma dirección (fijo, no libre)
_SESSION_START = 12  # UTC, apertura de traspaso / sesión americana temprana
_SESSION_END = 18    # UTC, fin de la ventana de entrada
_SESSION_CLOSE = 21  # UTC, cierre forzado de toda posición intradía


def _prep(df_a, df_b, n_fast, n_vol):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx]
    b = df_b.loc[idx]

    s = np.log(a["close"]) - np.log(b["close"])
    mean_fast = s.rolling(n_fast, min_periods=n_fast).mean()
    d = s - mean_fast

    ds = s.diff()
    sigma_ds = ds.rolling(n_vol, min_periods=n_vol).std()
    denom = sigma_ds * np.sqrt(n_fast)
    z_local = d / denom.replace(0.0, np.nan)

    ret_a = a["close"].pct_change()
    ret_b = b["close"].pct_change()
    sum_ret_a = ret_a.rolling(_K_DIR, min_periods=_K_DIR).sum()
    sum_ret_b = ret_b.rolling(_K_DIR, min_periods=_K_DIR).sum()
    same_direction = (
        (np.sign(sum_ret_a) == np.sign(sum_ret_b))
        & (sum_ret_a != 0)
        & (sum_ret_b != 0)
    )

    hour = pd.Series(idx.hour, index=idx)
    session_window = (hour >= _SESSION_START) & (hour < _SESSION_END)
    session_close = hour >= _SESSION_CLOSE

    out = pd.DataFrame(
        {
            "s": s,
            "mean_fast": mean_fast,
            "d": d,
            "sigma_ds": sigma_ds,
            "z_local": z_local,
            "sum_ret_a": sum_ret_a,
            "sum_ret_b": sum_ret_b,
            "same_direction": same_direction,
            "session_window": session_window,
            "session_close": session_close,
        },
        index=idx,
    )
    return out


def indicators(df_a, df_b, n_fast, n_vol, entry_z, stop_z, max_hold):
    return _prep(df_a, df_b, n_fast, n_vol)


def generate_signals(df_a, df_b, n_fast, n_vol, entry_z, stop_z, max_hold):
    ind = _prep(df_a, df_b, n_fast, n_vol)
    idx = ind.index

    z = ind["z_local"]
    ready = ind["same_direction"] & ind["session_window"]
    long_cond = ready & (z < -entry_z)
    short_cond = ready & (z > entry_z)  # entry_z > 0, por lo que long_cond y short_cond
                                         # nunca coinciden en la misma barra

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_held = 0

    z_vals = z.to_numpy()
    long_vals = long_cond.to_numpy()
    short_vals = short_cond.to_numpy()
    close_vals = ind["session_close"].to_numpy()

    for i in range(len(idx)):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if position == 0:
            if long_vals[i]:
                entries_long.iloc[i] = True
                position = 1
                bars_held = 0
            elif short_vals[i]:
                entries_short.iloc[i] = True
                position = -1
                bars_held = 0
        else:
            bars_held += 1
            if position == 1:
                if zi >= 0.0 or zi <= -stop_z or bars_held >= max_hold or close_vals[i]:
                    exits_long.iloc[i] = True
                    position = 0
                    bars_held = 0
            elif position == -1:
                if zi <= 0.0 or zi >= stop_z or bars_held >= max_hold or close_vals[i]:
                    exits_short.iloc[i] = True
                    position = 0
                    bars_held = 0

    return entries_long, exits_long, entries_short, exits_short