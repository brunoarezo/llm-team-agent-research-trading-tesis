import pandas as pd
import numpy as np

# Parámetros estructurales fijos (no libres): ventana de entrada en barras de
# 30min desde la apertura de la sesión europea, y longitud del ATR diario.
VENT_BARRAS = 3   # primeras 1.5h de la sesión europea
ATR_N_DIAS = 14   # lookback del ATR diario (estándar tipo Wilder simplificado)

PARAM_SPACE = {
    "k_atr": (0.5, 3.0, "float"),
    "rechazo": (0.2, 0.8, "float"),
    "ma_largo": (20, 200, "int"),
    "tp_atr": (0.5, 3.0, "float"),
    "stop_atr": (0.5, 3.0, "float"),
}


def _build_base(df, ma_largo, tp_atr, stop_atr):
    """Construye las series continuas comunes a indicators() y generate_signals()."""
    # Clave de sesión: día calendario de cada barra de 30min.
    session_key = pd.Series(df.index.normalize(), index=df.index)

    # --- Agregados diarios, calculados SOLO con información de días completos ---
    g_high = df["high"].groupby(session_key).max()
    g_low = df["low"].groupby(session_key).min()
    g_close = df["close"].groupby(session_key).last()

    prev_daily_close = g_close.shift(1)
    tr1 = g_high - g_low
    tr2 = (g_high - prev_daily_close).abs()
    tr3 = (g_low - prev_daily_close).abs()
    tr_daily = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr_daily = tr_daily.rolling(ATR_N_DIAS, min_periods=ATR_N_DIAS).mean()
    # Se desplaza UN día: el ATR usado en la sesión D solo conoce información
    # hasta el cierre de D-1 (nunca el rango del propio día D, aún en curso).
    atr_daily_avail = atr_daily.shift(1)
    prevclose_avail = g_close.shift(1)

    atr_dia = session_key.map(atr_daily_avail)
    prevclose = session_key.map(prevclose_avail)

    # --- Posición dentro de la sesión (solo usa el índice, no precios futuros) ---
    bar_num = session_key.groupby(session_key).cumcount()
    last_idx = df.groupby(session_key).tail(1).index
    is_last_bar = pd.Series(df.index.isin(last_idx), index=df.index)

    # --- Métricas intradía, todas causales (usan solo la barra actual o pasado) ---
    dd = (df["close"] - prevclose) / atr_dia

    rango = df["high"] - df["low"]
    rango_safe = rango.where(rango > 0, np.nan)
    rej = (df["close"] - df["low"]) / rango_safe

    ma = df["close"].rolling(ma_largo, min_periods=ma_largo).mean()

    tp_dist = tp_atr * atr_dia
    sl_dist = stop_atr * atr_dia

    out = pd.DataFrame(
        {
            "session_key": session_key,
            "dd": dd,
            "atr_dia": atr_dia,
            "prevclose": prevclose,
            "ma": ma,
            "rej": rej,
            "rango": rango,
            "bar_num": bar_num,
            "is_last_bar": is_last_bar.astype(int),
            "tp_dist": tp_dist,
            "sl_dist": sl_dist,
        },
        index=df.index,
    )
    return out


def indicators(df, k_atr, rechazo, ma_largo, tp_atr, stop_atr):
    base = _build_base(df, ma_largo, tp_atr, stop_atr)
    base["k_atr_umbral"] = -k_atr
    base["rechazo_umbral"] = rechazo
    return base.drop(columns=["session_key"])


def generate_signals(df, k_atr, rechazo, ma_largo, tp_atr, stop_atr):
    base = _build_base(df, ma_largo, tp_atr, stop_atr)

    dd = base["dd"]
    atr_dia = base["atr_dia"]
    ma = base["ma"]
    rej = base["rej"]
    bar_num = base["bar_num"]
    is_last_bar = base["is_last_bar"].astype(bool)
    session_key = base["session_key"]

    close = df["close"]
    low = df["low"]

    # Condición de entrada, evaluada solo sobre barras cerradas:
    # (a) caída de apertura extrema en unidades de ATR diario
    # (b) absorción: el cierre recupera buena parte del rango de la barra
    # (c) régimen de fondo alcista/lateral (ma_largo es multi-día, ~ma_largo
    #     de 100 barras de 30min equivale a varios días, por lo que NO entra
    #     en conflicto con una caída violenta de un único día como ocurriría
    #     con una media corta reactiva al propio desplome)
    cond_a = dd < -k_atr
    cond_b = rej >= rechazo
    cond_c = close > ma
    cond_ventana = bar_num < VENT_BARRAS

    entries_raw = (
        cond_a
        & cond_b
        & cond_c
        & cond_ventana
        & atr_dia.notna()
        & ma.notna()
        & rej.notna()
    ).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_session = None
    tp_price = np.nan
    sl_price = np.nan

    entries_raw_arr = entries_raw.to_numpy()
    close_arr = close.to_numpy()
    low_arr = low.to_numpy()
    atr_arr = atr_dia.to_numpy()
    is_last_arr = is_last_bar.to_numpy()
    session_arr = session_key.to_numpy()

    for i in range(n):
        if not in_position:
            if entries_raw_arr[i]:
                in_position = True
                entry_session = session_arr[i]
                entry_price = close_arr[i]
                entry_low = low_arr[i]
                atr_i = atr_arr[i]
                tp_price = entry_price + tp_atr * atr_i
                sl_price = entry_low - stop_atr * atr_i
                entries[i] = True
        else:
            hit_tp = close_arr[i] >= tp_price
            hit_sl = close_arr[i] <= sl_price
            session_end = is_last_arr[i] and session_arr[i] == entry_session
            if hit_tp or hit_sl or session_end:
                exits[i] = True
                in_position = False
                entry_session = None

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits