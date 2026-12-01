import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_corto": (3, 12, "int"),
    "vol_largo": (20, 60, "int"),
    "mult_choque": (1.3, 2.5, "float"),
    "mult_normal": (0.8, 1.3, "float"),
    "hold_bars": (3, 20, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, vol_corto, vol_largo, mult_choque, mult_normal, hold_bars):
    tr = _true_range(df)

    atr_corto = tr.rolling(vol_corto, min_periods=vol_corto).mean()
    atr_largo = tr.rolling(vol_largo, min_periods=vol_largo).mean()

    ratio = atr_corto / atr_largo

    lookback = vol_largo
    hubo_choque = ratio.rolling(lookback, min_periods=1).max().shift(1) >= mult_choque
    ratio_normalizada = ratio < mult_normal
    vela_alcista = df["close"] > df["open"]

    out = pd.DataFrame(index=df.index)
    out["atr_corto"] = atr_corto
    out["atr_largo"] = atr_largo
    out["ratio_vol"] = ratio
    out["hubo_choque"] = hubo_choque.astype(float)
    out["ratio_normalizada"] = ratio_normalizada.astype(float)
    out["vela_alcista"] = vela_alcista.astype(float)
    return out


def generate_signals(df, vol_corto, vol_largo, mult_choque, mult_normal, hold_bars):
    tr = _true_range(df)

    atr_corto = tr.rolling(vol_corto, min_periods=vol_corto).mean()
    atr_largo = tr.rolling(vol_largo, min_periods=vol_largo).mean()

    ratio = atr_corto / atr_largo

    lookback = vol_largo
    # choque de actividad visto en alguna barra CERRADA anterior a la actual,
    # usando shift(1) para no incluir la barra en curso en la ventana.
    hubo_choque = ratio.rolling(lookback, min_periods=1).max().shift(1) >= mult_choque

    ratio_normalizada = ratio < mult_normal
    vela_alcista = df["close"] > df["open"]

    entries = (hubo_choque & ratio_normalizada & vela_alcista).fillna(False)

    reactivacion_choque = ratio >= mult_choque

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    reactivacion_arr = reactivacion_choque.to_numpy()

    for i in entry_idx:
        limite = min(i + hold_bars, n - 1)
        salida_fijada = limite
        for j in range(i + 1, limite + 1):
            if reactivacion_arr[j]:
                salida_fijada = j
                break
        exits.iloc[salida_fijada] = True

    entries = entries & ~exits

    return entries, exits