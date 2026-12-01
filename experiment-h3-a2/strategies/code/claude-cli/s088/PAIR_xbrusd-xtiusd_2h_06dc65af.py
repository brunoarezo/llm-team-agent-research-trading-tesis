import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_anchor": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 2.0, "float"),
    "vol_q": (0.50, 0.95, "float"),
    "max_hold": (10, 300, "int"),
}


def indicators(df_a, df_b, n_anchor, entry_z, exit_z, vol_q, max_hold):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    # Diferencial de precio en log (r = log(brent) - log(wti))
    r = log_a - log_b

    # Ancla: mediana móvil causal de r
    anchor = r.rolling(n_anchor, min_periods=n_anchor).median()

    # Dispersión robusta: MAD escalado (1.4826) sobre la misma ventana
    abs_dev = (r - anchor).abs()
    mad = abs_dev.rolling(n_anchor, min_periods=n_anchor).median()
    s = 1.4826 * mad
    s_safe = s.where(s > 0)

    z = (r - anchor) / s_safe

    # Volatilidad conjunta: media de las vol. de los retornos log de cada pata
    # (se reutiliza n_anchor como ventana de volatilidad para no añadir un
    # sexto parámetro libre, ambos miden "cuánto se mueve el mercado" en el
    # mismo horizonte que la señal principal)
    ret_a = log_a.diff()
    ret_b = log_b.diff()
    vol_a = ret_a.rolling(n_anchor, min_periods=n_anchor).std()
    vol_b = ret_b.rolling(n_anchor, min_periods=n_anchor).std()
    v = (vol_a + vol_b) / 2.0

    # Filtro de régimen: cuantil móvil causal de v sobre las últimas 500 barras
    vol_threshold = v.rolling(500, min_periods=50).quantile(vol_q)
    regime_ok = v < vol_threshold

    df = pd.DataFrame(
        {
            "r": r,
            "anchor": anchor,
            "s": s,
            "z": z,
            "v": v,
            "vol_threshold": vol_threshold,
            "regime_ok": regime_ok,
        },
        index=df_a.index,
    )
    return df


def generate_signals(df_a, df_b, n_anchor, entry_z, exit_z, vol_q, max_hold):
    ind = indicators(df_a, df_b, n_anchor, entry_z, exit_z, vol_q, max_hold)

    z = ind["z"].to_numpy()
    regime_ok = ind["regime_ok"].fillna(False).to_numpy()
    valid = ind["z"].notna().to_numpy()

    n = len(df_a)
    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_held = 0

    for i in range(n):
        if position == 0:
            if not valid[i]:
                continue
            cheap = (z[i] < -entry_z) and regime_ok[i]
            expensive = (z[i] > entry_z) and regime_ok[i]
            if cheap:
                entries_long[i] = True
                position = 1
                bars_held = 0
            elif expensive:
                entries_short[i] = True
                position = -1
                bars_held = 0
        else:
            bars_held += 1
            revert = valid[i] and (abs(z[i]) < exit_z)
            timed_out = bars_held >= max_hold
            if revert or timed_out:
                if position == 1:
                    exits_long[i] = True
                else:
                    exits_short[i] = True
                position = 0
                bars_held = 0

    entries_long = pd.Series(entries_long, index=df_a.index)
    exits_long = pd.Series(exits_long, index=df_a.index)
    entries_short = pd.Series(entries_short, index=df_a.index)
    exits_short = pd.Series(exits_short, index=df_a.index)

    return entries_long, exits_long, entries_short, exits_short