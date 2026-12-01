import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_barras_racha": (2, 8, "int"),
    "k_caida": (0.5, 3.0, "float"),
    "hold_bars": (3, 30, "int"),
    "objetivo_atr": (0.3, 2.5, "float"),
}


def _atr(df, periodo=72):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=periodo, min_periods=periodo).mean()
    return atr


def _racha_info(close):
    down = close < close.shift(1)
    down = down.fillna(False)
    # id de grupo que cambia cada vez que la racha se rompe
    grupo = (~down).cumsum()
    # longitud de racha consecutiva de barras bajistas, 0 si la barra actual no es bajista
    racha = down.groupby(grupo).cumcount() if False else None
    return down


def _racha_len(close):
    down = (close < close.shift(1)).fillna(False)
    racha = np.zeros(len(close), dtype=int)
    contador = 0
    down_vals = down.values
    for i in range(len(down_vals)):
        if down_vals[i]:
            contador += 1
        else:
            contador = 0
        racha[i] = contador
    return pd.Series(racha, index=close.index)


def indicators(df, n_barras_racha, k_caida, hold_bars, objetivo_atr):
    close = df["close"]
    volume = df["volume"]

    atr72 = _atr(df, 72)
    racha_len = _racha_len(close)

    # Cierre de inicio de racha: close de (racha_len) barras atrás (antes de que empezara a caer)
    inicio_racha_close = close.shift(1)
    for _ in range(0):
        pass
    # Usamos un enfoque vectorizado: close.shift(racha_len) no es posible directamente
    # porque racha_len varia por fila. Lo calculamos con un bucle controlado.
    caida_acumulada = pd.Series(np.nan, index=close.index)
    close_vals = close.values
    racha_vals = racha_len.values
    for i in range(len(close_vals)):
        r = racha_vals[i]
        if r > 0 and i - r >= 0:
            caida_acumulada.iloc[i] = close_vals[i - r] - close_vals[i]
        else:
            caida_acumulada.iloc[i] = 0.0

    caida_en_atr = caida_acumulada / atr72

    vol_media72 = volume.rolling(window=72, min_periods=72).mean()
    volumen_confirma = volume > vol_media72

    out = pd.DataFrame(index=df.index)
    out["atr72"] = atr72
    out["racha_len"] = racha_len
    out["caida_acumulada"] = caida_acumulada
    out["caida_en_atr"] = caida_en_atr
    out["vol_media72"] = vol_media72
    out["volumen_confirma"] = volumen_confirma.astype(float)
    return out


def generate_signals(df, n_barras_racha, k_caida, hold_bars, objetivo_atr):
    ind = indicators(df, n_barras_racha, k_caida, hold_bars, objetivo_atr)
    close = df["close"]

    cond_racha = ind["racha_len"] >= n_barras_racha
    cond_caida = ind["caida_en_atr"] >= k_caida
    cond_volumen = ind["volumen_confirma"] >= 0.5

    entradas = (cond_racha & cond_caida & cond_volumen).fillna(False)

    n = len(df)
    salidas = pd.Series(False, index=df.index)
    atr72 = ind["atr72"]
    close_vals = close.values
    atr_vals = atr72.values
    entradas_vals = entradas.values

    entrada_activa_idx = None
    entrada_precio = None

    for i in range(n):
        if entrada_activa_idx is not None:
            barras_transcurridas = i - entrada_activa_idx
            atr_entrada = atr_vals[entrada_activa_idx]
            objetivo_alcanzado = (
                not np.isnan(atr_entrada)
                and (close_vals[i] - entrada_precio) >= objetivo_atr * atr_entrada
            )
            if barras_transcurridas >= hold_bars or objetivo_alcanzado:
                salidas.iloc[i] = True
                entrada_activa_idx = None
                entrada_precio = None
                continue

        if entradas_vals[i] and entrada_activa_idx is None:
            entrada_activa_idx = i
            entrada_precio = close_vals[i]

    return entradas, salidas