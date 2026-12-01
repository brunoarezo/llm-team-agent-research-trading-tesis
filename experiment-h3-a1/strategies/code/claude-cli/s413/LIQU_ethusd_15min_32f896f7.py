import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_atr": (10, 150, "int"),
    "n_caida": (2, 20, "int"),
    "k_atr": (1.0, 5.0, "float"),
    "pct_vol": (50.0, 97.0, "float"),
    "hold_bars": (2, 24, "int"),
}


def indicators(df, n_atr, n_caida, k_atr, pct_vol, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]
    prev_close = close.shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(n_atr, min_periods=n_atr).mean()
    atr_ret = atr / close.shift(1)

    caida = close.pct_change(n_caida)

    vol_pct_rank = (
        volume.rolling(200, min_periods=50)
        .apply(lambda x: (pd.Series(x).rank(pct=True).iloc[-1]) * 100, raw=False)
    )

    rango_barra = (close - low) / (high - low).replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_ret"] = atr_ret
    out["caida_acumulada"] = caida
    out["umbral_caida"] = -k_atr * atr_ret
    out["vol_percentil_rank"] = vol_pct_rank
    out["pct_vol_umbral"] = pct_vol
    out["rango_barra"] = rango_barra
    out["ganancia_desde_entrada_potencial"] = np.nan  # placeholder informativo, no usado en señal
    return out


def generate_signals(df, n_atr, n_caida, k_atr, pct_vol, hold_bars):
    ind = indicators(df, n_atr, n_caida, k_atr, pct_vol, hold_bars)

    close = df["close"]
    low = df["low"]

    cond_caida = ind["caida_acumulada"] < ind["umbral_caida"]
    cond_vol = ind["vol_percentil_rank"] > pct_vol
    cond_absorcion = close > low

    entradas = (cond_caida & cond_vol & cond_absorcion).fillna(False)

    n = len(df)
    salidas = pd.Series(False, index=df.index)

    entry_idx_positions = np.flatnonzero(entradas.to_numpy())
    atr_ret_vals = ind["atr_ret"].to_numpy()
    close_vals = close.to_numpy()

    for pos in entry_idx_positions:
        entry_close = close_vals[pos]
        atr_ret_at_entry = atr_ret_vals[pos]
        limite_tiempo = min(pos + hold_bars, n - 1)

        salida_pos = limite_tiempo
        if not np.isnan(atr_ret_at_entry):
            objetivo_ganancia = k_atr * atr_ret_at_entry
            for j in range(pos + 1, limite_tiempo + 1):
                ganancia = (close_vals[j] / entry_close) - 1.0
                if ganancia >= objetivo_ganancia:
                    salida_pos = j
                    break
        salidas.iloc[salida_pos] = True

    return entradas, salidas