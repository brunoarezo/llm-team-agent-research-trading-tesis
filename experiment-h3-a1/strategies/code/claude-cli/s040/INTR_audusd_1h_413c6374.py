import numpy as np
import pandas as pd

PARAM_SPACE = {
    "hora_ini": (0, 6, "int"),
    "hora_fin": (7, 12, "int"),
    "k_atr": (0.3, 2.5, "float"),
    "atr_periodo": (10, 30, "int"),
    "hold_bars": (2, 12, "int"),
}


def _session_return(df, hora_ini, hora_fin):
    horas = df.index.hour
    en_sesion = (horas >= hora_ini) & (horas < hora_fin) if hora_ini < hora_fin else \
        ((horas >= hora_ini) | (horas < hora_fin))

    fechas = pd.Series(df.index.date, index=df.index)
    close = df["close"]

    precio_ini = close.where(en_sesion).groupby(fechas).transform("first")
    precio_fin = close.where(en_sesion).groupby(fechas).transform("last")

    ret_sesion = (precio_fin - precio_ini) / precio_ini

    es_barra_fin = en_sesion & (horas == (hora_fin - 1) % 24)

    ret_publicado = pd.Series(np.nan, index=df.index)
    ret_publicado[es_barra_fin] = ret_sesion[es_barra_fin]
    ret_publicado = ret_publicado.ffill()

    return ret_publicado, es_barra_fin


def indicators(df, hora_ini, hora_fin, k_atr, atr_periodo, hold_bars):
    high, low, close = df["high"], df["low"], df["close"]
    prev_close = close.shift(1)

    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_periodo, min_periods=atr_periodo).mean()

    ret_sesion, es_barra_fin = _session_return(df, hora_ini, hora_fin)

    umbral_dist = ret_sesion / (atr / close)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["ret_sesion_asiatica"] = ret_sesion
    out["barra_apertura_europea"] = es_barra_fin.astype(float)
    out["umbral_distancia_atr"] = umbral_dist
    return out


def generate_signals(df, hora_ini, hora_fin, k_atr, atr_periodo, hold_bars):
    ind = indicators(df, hora_ini, hora_fin, k_atr, atr_periodo, hold_bars)

    atr_frac = ind["atr"] / df["close"]
    condicion = (
        ind["barra_apertura_europea"].astype(bool)
        & (ind["ret_sesion_asiatica"] < 0)
        & (ind["ret_sesion_asiatica"].abs() > (k_atr * atr_frac))
        & ind["atr"].notna()
    )

    entradas = condicion.fillna(False)

    idx_pos = pd.Series(np.arange(len(df)), index=df.index)
    entry_positions = idx_pos[entradas]
    exit_positions = (entry_positions + hold_bars).clip(upper=len(df) - 1)

    salidas = pd.Series(False, index=df.index)
    salidas.iloc[exit_positions.values] = True

    return entradas, salidas