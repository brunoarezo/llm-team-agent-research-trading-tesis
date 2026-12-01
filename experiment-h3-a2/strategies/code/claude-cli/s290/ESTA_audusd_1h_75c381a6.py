import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_asia": (3, 12, "int"),
    "umbral_ret": (0.2, 2.0, "float"),
    "hold_bars": (2, 10, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}


def _atr(df, periodo=14):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(periodo, min_periods=periodo).mean()


def indicators(df, ventana_asia, umbral_ret, hold_bars, stop_atr):
    atr14 = _atr(df, 14)
    ret_ventana = df["close"] - df["close"].shift(ventana_asia)
    ratio_ret_atr = ret_ventana / atr14

    hora_entrada = 6
    es_barra_entrada = (df.index.hour == hora_entrada)

    out = pd.DataFrame(index=df.index)
    out["atr14"] = atr14
    out["ret_ventana"] = ret_ventana
    out["ratio_ret_atr"] = ratio_ret_atr
    out["es_barra_entrada"] = es_barra_entrada.astype(float)
    return out


def generate_signals(df, ventana_asia, umbral_ret, hold_bars, stop_atr):
    ind = indicators(df, ventana_asia, umbral_ret, hold_bars, stop_atr)

    hora_entrada = 6
    es_barra_entrada = (df.index.hour == hora_entrada)

    condicion_debilidad = (ind["ratio_ret_atr"] < -umbral_ret) & ind["ratio_ret_atr"].notna()
    entries = (es_barra_entrada & condicion_debilidad).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    low = df["low"].values
    atr_vals = ind["atr14"].values
    entry_idx = np.flatnonzero(entries.values)

    for i in entry_idx:
        precio_entrada = close[i]
        atr_en_entrada = atr_vals[i]
        if np.isnan(atr_en_entrada):
            continue
        nivel_stop = precio_entrada - stop_atr * atr_en_entrada

        limite_tiempo = min(i + hold_bars, n - 1)
        idx_salida = limite_tiempo

        for j in range(i + 1, limite_tiempo + 1):
            if low[j] <= nivel_stop:
                idx_salida = j
                break

        exits.iloc[idx_salida] = True

    return entries, exits