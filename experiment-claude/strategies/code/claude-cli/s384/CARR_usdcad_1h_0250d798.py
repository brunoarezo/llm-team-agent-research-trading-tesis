import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_largo": (80, 300, "int"),
    "ma_corto": (10, 40, "int"),
    "retro_barras": (3, 15, "int"),
    "retro_max_atr": (0.5, 3.0, "float"),
    "hold_bars": (5, 40, "int"),
}


def indicators(df, ma_largo, ma_corto, retro_barras, retro_max_atr, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_largo = close.rolling(ma_largo).mean()

    close_hace_retro = close.shift(retro_barras)

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr14 = tr.rolling(14).mean()

    max_ma_corto = high.rolling(ma_corto).max().shift(1)

    retroceso = max_ma_corto - close

    hora_utc = df.index.hour
    en_franja = (hora_utc >= 14) & (hora_utc <= 16)

    tendencia_alcista = close > sma_largo
    retroceso_superficial = close < close_hace_retro
    retroceso_contenido = retroceso <= (retro_max_atr * atr14)

    objetivo_salida = close_hace_retro.rolling(retro_barras).max()

    out = pd.DataFrame(index=df.index)
    out["sma_largo"] = sma_largo
    out["close_hace_retro"] = close_hace_retro
    out["atr14"] = atr14
    out["max_ma_corto"] = max_ma_corto
    out["retroceso"] = retroceso
    out["en_franja"] = en_franja.astype(float)
    out["tendencia_alcista"] = tendencia_alcista.astype(float)
    out["retroceso_superficial"] = retroceso_superficial.astype(float)
    out["retroceso_contenido"] = retroceso_contenido.astype(float)
    out["objetivo_salida"] = objetivo_salida

    return out


def generate_signals(df, ma_largo, ma_corto, retro_barras, retro_max_atr, hold_bars):
    ind = indicators(df, ma_largo, ma_corto, retro_barras, retro_max_atr, hold_bars)

    close = df["close"]

    entradas = (
        (ind["tendencia_alcista"] == 1.0)
        & (ind["retroceso_superficial"] == 1.0)
        & (ind["retroceso_contenido"] == 1.0)
        & (ind["en_franja"] == 1.0)
    ).fillna(False)

    objetivo_max_previo = ind["close_hace_retro"].rolling(retro_barras).max()

    n = len(df)
    salidas = pd.Series(False, index=df.index)

    entry_indices = np.where(entradas.values)[0]
    objetivo_arr = objetivo_max_previo.values
    close_arr = close.values

    for idx in entry_indices:
        objetivo = objetivo_arr[idx]
        limite = min(idx + hold_bars, n - 1)
        salida_idx = None
        for j in range(idx + 1, limite + 1):
            if not np.isnan(objetivo) and close_arr[j] > objetivo:
                salida_idx = j
                break
        if salida_idx is None:
            salida_idx = limite
        salidas.iloc[salida_idx] = True

    return entradas, salidas