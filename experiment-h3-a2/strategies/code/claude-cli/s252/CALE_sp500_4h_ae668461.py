import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_ini": (1, 2, "int"),        # 1=martes, 2=miércoles (weekday: lunes=0)
    "frac_cierre": (0.15, 0.5, "float"),
    "ma_n": (10, 60, "int"),
    "hold_bars": (2, 12, "int"),
}


def indicators(df, dia_ini, frac_cierre, ma_n, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    rango = high - low
    pos_en_rango = (close - low) / rango.replace(0, np.nan)

    ma = close.rolling(window=ma_n, min_periods=ma_n).mean()

    weekday = pd.Series(df.index.weekday, index=df.index)
    dia_ok = (weekday == dia_ini) | (weekday == (dia_ini + 1))

    out = pd.DataFrame(index=df.index)
    out["pos_en_rango"] = pos_en_rango
    out["ma_close"] = ma
    out["dia_ok"] = dia_ok.astype(float)
    out["close_bajo_ma"] = (close < ma).astype(float)
    return out


def generate_signals(df, dia_ini, frac_cierre, ma_n, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    rango = high - low
    pos_en_rango = (close - low) / rango.replace(0, np.nan)

    ma = close.rolling(window=ma_n, min_periods=ma_n).mean()

    weekday = pd.Series(df.index.weekday, index=df.index)
    dia_ok = (weekday == dia_ini) | (weekday == (dia_ini + 1))

    condicion_entrada = dia_ok & (pos_en_rango < frac_cierre) & (close < ma)
    condicion_entrada = condicion_entrada.fillna(False)

    # Entrada en la apertura de la barra siguiente: la señal calculada en la
    # barra t se traslada a t+1 (shift(1), nunca shift negativo).
    entries = condicion_entrada.shift(1).fillna(False)
    entries = entries.astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    recuperacion_media = (close > ma).fillna(False)

    entry_idx = np.flatnonzero(entries.values)
    for i in entry_idx:
        limite = min(i + hold_bars, n - 1)
        salida_forzada = limite
        salida_anticipada = None
        for j in range(i, limite + 1):
            if recuperacion_media.iloc[j]:
                salida_anticipada = j
                break
        j_salida = salida_anticipada if salida_anticipada is not None else salida_forzada
        exits.iloc[j_salida] = True

    return entries, exits