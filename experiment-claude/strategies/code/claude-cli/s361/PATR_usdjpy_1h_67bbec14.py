import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_vacio": (18, 23, "int"),
    "k_franja": (1, 3, "int"),
    "z_concesion": (0.8, 2.5, "float"),
    "n_vol": (10, 60, "int"),
    "n_tend": (20, 100, "int"),
}


def indicators(df, hora_vacio, k_franja, z_concesion, n_vol, n_tend):
    close = df["close"]

    ret_h = close.pct_change()
    sigma = ret_h.rolling(n_vol, min_periods=n_vol).std()

    r_franja = close / close.shift(k_franja) - 1
    r_franja_norm = r_franja / sigma

    sma_tend = close.rolling(n_tend, min_periods=n_tend).mean()

    es_hora_vacio = pd.Series(df.index.hour == hora_vacio, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["sigma"] = sigma
    out["r_franja"] = r_franja
    out["r_franja_norm"] = r_franja_norm
    out["sma_tend"] = sma_tend
    out["es_hora_vacio"] = es_hora_vacio

    return out


def generate_signals(df, hora_vacio, k_franja, z_concesion, n_vol, n_tend):
    close = df["close"]
    ind = indicators(df, hora_vacio, k_franja, z_concesion, n_vol, n_tend)

    concesion_anomala = ind["r_franja_norm"] < -z_concesion
    por_encima_tendencia = close > ind["sma_tend"]

    entries = (
        ind["es_hora_vacio"]
        & concesion_anomala
        & por_encima_tendencia
        & ind["sigma"].notna()
        & ind["sma_tend"].notna()
        & ind["r_franja"].notna()
    )
    entries = entries.fillna(False)

    # Salida: horizonte fijo (acoplado a k_franja para respetar el límite de
    # 5 parámetros) + stop por volatilidad calculada en el momento de la entrada.
    hold_bars = int(round(2 + (k_franja - 1) * 2))  # k_franja=1 -> 2, k_franja=3 -> 6
    k_stop = 1.5

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    sigma_vals = ind["sigma"].to_numpy()

    open_until = -1  # índice hasta el cual ya hay una posición abierta (no superponer)

    for i in entry_idx:
        if i <= open_until:
            continue
        entry_price = close_vals[i]
        entry_sigma = sigma_vals[i]
        if not np.isfinite(entry_sigma):
            continue
        stop_price = entry_price - k_stop * entry_sigma
        horizon_i = min(i + hold_bars, n - 1)

        exit_i = horizon_i
        for j in range(i + 1, horizon_i + 1):
            if close_vals[j] < stop_price:
                exit_i = j
                break

        exits.iloc[exit_i] = True
        open_until = exit_i

    return entries, exits