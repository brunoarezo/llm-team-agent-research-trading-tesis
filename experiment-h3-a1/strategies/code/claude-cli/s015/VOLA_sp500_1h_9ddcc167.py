import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_period": (10, 30, "int"),
    "gap_threshold": (0.3, 1.5, "float"),
    "max_hold_bars": (3, 10, "int"),
}


def _session_open_bar_mask(df, gap_threshold, atr_period):
    """Identifica la primera barra cerrada tras la apertura de contado (13:30 UTC)
    y calcula el hueco normalizado por ATR respecto al cierre previo a la apertura."""
    idx = df.index
    hour = idx.hour
    minute = idx.minute

    prev_close = df["close"].shift(1)
    high_low = df["high"] - df["low"]
    high_pc = (df["high"] - prev_close).abs()
    low_pc = (df["low"] - prev_close).abs()
    tr = pd.concat([high_low, high_pc, low_pc], axis=1).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    # barra que cubre 13:30 UTC (apertura NYSE) o la primera disponible tras ella,
    # dentro de cada día, usando solo información ya conocida hasta esa barra.
    is_open_bar = (hour == 13) & (minute >= 30)
    # fallback: si el timeframe no alinea exactamente a 13:30, tomar la primera
    # barra de cada día con hour >= 13 y hour < 14 (ventana horaria de apertura)
    is_open_bar = is_open_bar | ((hour == 14) & (minute == 0))

    day = idx.normalize()
    # última barra de cada día que ocurre ANTES de la apertura (hour < 13, o ==13 y minute<30)
    pre_open = (hour < 13) | ((hour == 13) & (minute < 30))

    df_tmp = pd.DataFrame({
        "day": day,
        "close": df["close"],
        "pre_open": pre_open,
        "is_open_bar": is_open_bar,
    }, index=idx)

    # cierre previo a la apertura: último close con pre_open==True dentro del mismo día,
    # propagado hacia adelante solo con información pasada (ffill), nunca futura.
    pre_open_close = df_tmp["close"].where(df_tmp["pre_open"])
    pre_open_close_by_day = pre_open_close.groupby(df_tmp["day"]).ffill()

    # marcar solo la PRIMERA barra de apertura de cada día (para no repetir señal
    # en barras posteriores que también caigan en la ventana horaria)
    open_bar_flag = df_tmp["is_open_bar"] & (~df_tmp["is_open_bar"].groupby(df_tmp["day"]).cumsum().shift(1).fillna(0).astype(bool))

    gap = (df["close"] - pre_open_close_by_day) / atr.replace(0, np.nan)

    return open_bar_flag, gap, pre_open_close_by_day, atr, df_tmp["day"]


def indicators(df, atr_period, gap_threshold, max_hold_bars):
    open_bar_flag, gap, pre_open_close_by_day, atr, day = _session_open_bar_mask(
        df, gap_threshold, atr_period
    )

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["pre_open_close"] = pre_open_close_by_day
    out["gap_norm"] = gap
    out["is_open_bar"] = open_bar_flag.astype(float)
    return out


def generate_signals(df, atr_period, gap_threshold, max_hold_bars):
    open_bar_flag, gap, pre_open_close_by_day, atr, day = _session_open_bar_mask(
        df, gap_threshold, atr_period
    )

    hour = df.index.hour
    minute = df.index.minute

    # entrada: en la barra de apertura, hueco negativo y magnitud > umbral
    entries = open_bar_flag & (gap < 0) & (gap.abs() > gap_threshold)
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    # cierre de sesión de contado: barra con hour==19 (última hora antes de 20:00 UTC)
    # o la barra cuyo hour==20 y minute==0, tomamos la ventana 19:00-19:59 como cierre de sesión
    session_close_bar = (hour == 19) & (minute >= 0)

    entry_positions = np.where(entries.values)[0]

    close_vals = df["close"].values
    preopen_vals = pre_open_close_by_day.values
    day_vals = day.values

    for pos in entry_positions:
        entry_day = day_vals[pos]
        target_close_recovered_level = preopen_vals[pos]

        exit_pos = None
        # buscar hacia adelante dentro del mismo día (o hasta max_hold_bars),
        # sin mirar más allá de lo que ya ocurrió (solo iteramos índices futuros
        # respecto a la entrada, evaluando barra a barra, lo cual es válido
        # porque la decisión de salida en la barra i solo usa datos de la barra i)
        limit = min(pos + max_hold_bars, n - 1)
        for j in range(pos + 1, limit + 1):
            if day_vals[j] != entry_day:
                # salió de la sesión: forzar salida en la última barra del día anterior
                exit_pos = j - 1 if j - 1 > pos else pos
                break
            # hueco cerrado: el precio recupera el nivel previo a la apertura
            if close_vals[j] >= target_close_recovered_level:
                exit_pos = j
                break
            if session_close_bar[j]:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = limit

        if exit_pos > pos:
            exits.iloc[exit_pos] = True
        elif exit_pos == pos:
            # no hay barra futura disponible en el día; forzar salida en la última
            # barra del array si es posterior a la entrada
            if pos < n - 1:
                exits.iloc[pos + 1] = True

    return entries, exits