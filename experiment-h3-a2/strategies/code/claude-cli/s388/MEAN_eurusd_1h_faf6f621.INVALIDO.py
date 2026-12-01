import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (10, 60, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "pct_rango": (0.1, 0.6, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, ventana, z_entrada, pct_rango, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(ventana, min_periods=ventana).mean()
    ret = close.pct_change()
    std_ret = ret.rolling(ventana, min_periods=ventana).std()

    # desviacion normalizada respecto a la media larga
    z = (close - sma) / (std_ret * np.sqrt(ventana))

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(24, min_periods=24).mean()
    atr_norm = atr / close

    # percentil causal del rango normalizado sobre las ultimas 500 barras
    atr_pct_rank = atr_norm.rolling(500, min_periods=50).apply(
        lambda x: (x <= x[-1]).mean(), raw=True
    )

    out = pd.DataFrame(
        {
            "sma": sma,
            "std_ret": std_ret,
            "z": z,
            "atr_norm": atr_norm,
            "atr_pct_rank": atr_pct_rank,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ventana, z_entrada, pct_rango, hold_max):
    close = df["close"]
    low = df["low"]

    ind = indicators(df, ventana, z_entrada, pct_rango, hold_max)
    sma = ind["sma"]
    z = ind["z"]
    atr_pct_rank = ind["atr_pct_rank"]

    # (1) desviacion fuerte a la baja respecto a la media
    cond_z = z < -z_entrada
    # (2) regimen de rango tranquilo: sin informacion nueva que justifique el movimiento
    cond_rango = atr_pct_rank < pct_rango
    # (3) la barra de señal no sigue cayendo hasta su propio minimo
    cond_no_caida = close > low

    entries = (cond_z & cond_rango & cond_no_caida).fillna(False)

    # cruce al alza de la SMA, usando solo datos hasta la barra actual
    cross_up = (close > sma) & (close.shift(1) <= sma.shift(1))
    cross_up = cross_up.fillna(False)

    # barras transcurridas desde la ultima entrada (causal: solo usa entradas pasadas)
    idx = np.arange(len(df))
    entry_idx = np.where(entries.values, idx, np.nan)
    last_entry_idx = pd.Series(entry_idx, index=df.index).ffill()
    bars_since_entry = idx - last_entry_idx.values
    exit_time = pd.Series(bars_since_entry >= hold_max, index=df.index)
    exit_time = exit_time & last_entry_idx.notna()

    exits = (cross_up | exit_time).fillna(False)

    return entries.astype(bool), exits.astype(bool)