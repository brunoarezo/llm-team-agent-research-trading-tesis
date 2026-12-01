import pandas as pd
import numpy as np

HORA_CIERRE = 20    # UTC, cierre del contado americano (ndx)
HORA_APERTURA = 15  # UTC, primera hora completa tras la reapertura del contado

PARAM_SPACE = {
    "n_noches": (2, 10, "int"),
    "umbral_agotamiento": (0.5, 4.0, "float"),
    "atr_n": (5, 30, "int"),
    "hold_bars": (10, 40, "int"),
}


def _atr_pct(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    return atr / df["close"]


def _racha_overnight(df, n_noches):
    hour = df.index.hour
    is_close_bar = hour == HORA_CIERRE
    is_open_bar = hour == HORA_APERTURA

    # ultimo precio de cierre de contado conocido, propagado de forma causal (ffill, nunca bfill)
    last_close_price = df["close"].where(is_close_bar).ffill()

    # retorno overnight ya materializado: solo se "revela" en la barra de apertura,
    # y usa el close de esa misma barra (ya cerrada) contra el ultimo cierre previo
    overnight_ret = np.log(df["close"] / last_close_price)
    overnight_ret_at_open = overnight_ret.where(is_open_bar)

    # serie reducida a una observacion por noche, para sumar de forma trailing
    overnight_only = overnight_ret_at_open[is_open_bar]
    racha_open = overnight_only.rolling(n_noches, min_periods=n_noches).sum()

    # se propaga hacia adelante hasta que se materialice la siguiente noche: causal
    racha = racha_open.reindex(df.index).ffill()
    return racha, is_close_bar, is_open_bar


def indicators(df, n_noches, umbral_agotamiento, atr_n, hold_bars):
    racha, is_close_bar, is_open_bar = _racha_overnight(df, n_noches)
    atr_pct = _atr_pct(df, atr_n)
    umbral = umbral_agotamiento * atr_pct
    agotamiento = racha > umbral

    out = pd.DataFrame(index=df.index)
    out["racha_overnight"] = racha
    out["atr_pct"] = atr_pct
    out["umbral_agotamiento_nivel"] = umbral
    out["agotamiento"] = agotamiento.astype(float)
    out["is_close_bar"] = is_close_bar.astype(float)
    out["is_open_bar"] = is_open_bar.astype(float)
    return out


def generate_signals(df, n_noches, umbral_agotamiento, atr_n, hold_bars):
    racha, is_close_bar, is_open_bar = _racha_overnight(df, n_noches)
    atr_pct = _atr_pct(df, atr_n)
    agotamiento = racha > (umbral_agotamiento * atr_pct)

    datos_listos = racha.notna() & atr_pct.notna()

    # entrada: cierra la barra de cierre de sesion, salvo racha overnight alcista agotada
    entries = is_close_bar & datos_listos & (~agotamiento)
    entries = entries.fillna(False).astype(bool)

    # barras transcurridas desde la ultima entrada, calculado por posicion (causal)
    entry_id = entries.cumsum()
    posiciones = pd.Series(np.arange(len(df)), index=df.index)
    inicio_grupo = posiciones.groupby(entry_id).transform("first")
    bars_since_entry = posiciones - inicio_grupo

    hay_posicion_previa = entry_id > 0
    salida_por_hora = is_open_bar & hay_posicion_previa
    salida_por_tiempo = (bars_since_entry >= hold_bars) & hay_posicion_previa

    exits = (salida_por_hora | salida_por_tiempo) & (~entries)
    exits = exits.fillna(False).astype(bool)

    return entries, exits