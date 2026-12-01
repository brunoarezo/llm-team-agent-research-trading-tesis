import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "umbral_posicion": (0.5, 0.95, "float"),
    "vent_vol": (5, 50, "int"),
    "stop_frac": (0.3, 2.0, "float"),
    "vent_atr": (10, 150, "int"),
}


def _day_keys(df):
    # Clave de día (sin asumir columnas extra en el índice)
    return df.index.normalize()


def indicators(df, umbral_posicion, vent_vol, stop_frac, vent_atr):
    day = _day_keys(df)
    grp = df.groupby(day)

    # --- Rango intradía acumulado usando solo barras ya cerradas (causal) ---
    max_dia = grp["high"].cummax()
    min_dia = grp["low"].cummin()
    rango_dia = (max_dia - min_dia).replace(0, np.nan)
    pos_ratio = (df["close"] - min_dia) / rango_dia

    # --- Retorno del día hasta la barra actual ---
    open_primera_barra = grp["open"].transform("first")
    day_ret = df["close"] / open_primera_barra - 1.0

    # --- Volumen relativo a la media de la misma hora en vent_vol días previos ---
    time_tod = df.index.time
    vol_avg = (
        df.groupby(time_tod)["volume"]
        .transform(lambda s: s.shift(1).rolling(int(vent_vol), min_periods=1).mean())
    )

    # --- ATR causal sobre vent_atr barras ---
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(int(vent_atr), min_periods=int(vent_atr)).mean()

    # --- Identificación de la última y penúltima barra de cada sesión ---
    rev_rank = grp.cumcount(ascending=False)  # 0 = última barra del día
    is_last = rev_rank == 0
    is_penult = rev_rank == 1

    out = pd.DataFrame(index=df.index)
    out["pos_ratio"] = pos_ratio
    out["day_ret"] = day_ret
    out["volume"] = df["volume"]
    out["vol_avg"] = vol_avg
    out["atr"] = atr
    out["min_dia"] = min_dia
    out["max_dia"] = max_dia
    out["is_last_bar"] = is_last
    out["is_penult_bar"] = is_penult
    out["umbral_posicion"] = umbral_posicion
    out["stop_frac"] = stop_frac
    return out


def generate_signals(df, umbral_posicion, vent_vol, stop_frac, vent_atr):
    ind = indicators(df, umbral_posicion, vent_vol, stop_frac, vent_atr)

    is_last = ind["is_last_bar"].fillna(False)

    # Valores evaluados sobre la barra ya cerrada (penúltima), trasladados
    # a la fila de la última barra (donde se ejecuta la entrada en la apertura).
    pos_ratio_prev = ind["pos_ratio"].shift(1)
    day_ret_prev = ind["day_ret"].shift(1)
    vol_prev = ind["volume"].shift(1)
    vol_avg_prev = ind["vol_avg"].shift(1)
    atr_prev = ind["atr"].shift(1)
    min_dia_prev = ind["min_dia"].shift(1)

    cond_pos = pos_ratio_prev > umbral_posicion
    cond_ret = day_ret_prev > 0
    cond_vol = vol_prev > vol_avg_prev

    # Nivel de entrada = apertura de la última barra. El stop de protección se
    # fija a stop_frac * ATR(vent_atr) por debajo de ese nivel. Como la
    # posición se abre y se cierra dentro de la misma barra (siempre se sale
    # al cierre de esa barra), el stop se traduce en un filtro de entrada: no
    # se entra si ese nivel de stop ya estaría roto por el mínimo del día
    # hasta el momento, es decir, si no queda margen real de protección.
    entry_level = df["open"]
    stop_level = entry_level - stop_frac * atr_prev
    stop_ok = stop_level > min_dia_prev

    cond = cond_pos & cond_ret & cond_vol & stop_ok

    entries = (is_last & cond).fillna(False)
    exits = is_last.fillna(False)

    entries = entries.reindex(df.index).fillna(False).astype(bool)
    exits = exits.reindex(df.index).fillna(False).astype(bool)

    return entries, exits