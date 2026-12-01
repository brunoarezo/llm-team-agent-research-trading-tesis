import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_caida": (1.0, 4.0, "float"),
    "k_tics": (1.5, 6.0, "float"),
    "n_vol": (48, 192, "int"),
    "umbral_contexto": (0.03, 0.12, "float"),
    "tp_atr": (0.5, 3.0, "float"),
}

N_CONTEXTO = 96
HOLD_MAX = 8
SL_ATR = 2.0


def indicators(df, k_caida, k_tics, n_vol, umbral_contexto, tp_atr):
    close = df["close"]
    volume = df["volume"]

    r = close.pct_change()
    sigma = r.rolling(n_vol, min_periods=n_vol).std()

    vol_ma = volume.rolling(n_vol, min_periods=n_vol).mean()
    vol_ratio = volume / vol_ma

    ret_contexto_total = close.pct_change(N_CONTEXTO)
    ret_contexto_excl_signal = (
        (1.0 + ret_contexto_total) / (1.0 + r) - 1.0
    )

    caida_forzada = (r < 0) & (r <= -k_caida * sigma)
    subasta = vol_ratio >= k_tics
    caida_local = ret_contexto_excl_signal > -umbral_contexto

    señal = caida_forzada & subasta & caida_local

    out = pd.DataFrame(index=df.index)
    out["retorno"] = r
    out["sigma"] = sigma
    out["umbral_caida"] = -k_caida * sigma
    out["vol_ratio"] = vol_ratio
    out["ret_contexto_excl_signal"] = ret_contexto_excl_signal
    out["señal_cruda"] = señal.astype(bool)
    return out


def generate_signals(df, k_caida, k_tics, n_vol, umbral_contexto, tp_atr):
    ind = indicators(df, k_caida, k_tics, n_vol, umbral_contexto, tp_atr)
    close = df["close"]
    sigma = ind["sigma"]

    señal_cruda = ind["señal_cruda"].fillna(False).astype(bool)

    # Entrada en la apertura de la barra siguiente a la señal (barra cerrada)
    entradas = señal_cruda.shift(1).fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entradas.to_numpy())
    close_vals = close.to_numpy()
    sigma_vals = sigma.to_numpy()

    for i in entry_idx:
        entry_price = close_vals[i]
        entry_sigma = sigma_vals[i - 1] if i - 1 >= 0 else np.nan
        if not np.isfinite(entry_sigma) or entry_sigma <= 0:
            entry_sigma = 0.0

        tp_price = entry_price * (1.0 + tp_atr * entry_sigma)
        sl_price = entry_price * (1.0 - SL_ATR * entry_sigma)

        limite = min(i + HOLD_MAX, n - 1)
        salida_idx = limite

        for j in range(i, limite + 1):
            precio_j = close_vals[j]
            if precio_j >= tp_price or precio_j <= sl_price:
                salida_idx = j
                break

        exits.iloc[salida_idx] = True

    entradas = entradas.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entradas, exits