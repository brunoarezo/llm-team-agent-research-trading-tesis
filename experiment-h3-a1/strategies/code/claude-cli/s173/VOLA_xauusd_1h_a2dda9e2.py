import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "k_rango": (0.3, 1.5, "float"),
    "stop_atr": (0.5, 4.0, "float"),
    "h_asia_ini": (20, 23, "int"),
    "h_lon_fin": (9, 13, "int"),
}


def _session_context(df, atr_n, h_asia_ini, h_lon_fin):
    """Calcula, sin usar información futura, el máximo de la ventana asiática
    vigente para cada barra y el ATR hasta esa barra."""
    hours = df.index.hour
    dates = df.index.normalize()

    # Día de sesión: la ventana asiática (h_asia_ini..23:59 y 00:00..05:59 UTC)
    # pertenece al día de Londres/continuación que sigue. Si h_asia_ini=23,
    # las barras entre las 23:00 y 23:59 se asignan al día siguiente.
    session_day = dates.copy()
    session_day = np.where(hours >= h_asia_ini, dates + pd.Timedelta(days=1), dates)
    session_day = pd.Index(session_day)

    is_asia = (hours >= h_asia_ini) | (hours < 6)
    is_london_window = (hours >= 7) & (hours < h_lon_fin)

    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    tmp = pd.DataFrame(
        {
            "session_day": session_day,
            "is_asia": is_asia,
            "is_london_window": is_london_window,
            "high": high,
            "low": low,
            "atr": atr,
        },
        index=df.index,
    )

    # Acumulados solo dentro de la ventana asiática de cada sesión, usando
    # exclusivamente información pasada (expanding dentro del grupo).
    asia_high = tmp["high"].where(tmp["is_asia"])
    asia_low = tmp["low"].where(tmp["is_asia"])

    grp = tmp.groupby("session_day")
    asia_high_running = asia_high.groupby(tmp["session_day"]).cummax()
    asia_low_running = asia_low.groupby(tmp["session_day"]).cummin()

    # Propagar hacia adelante el último valor conocido de la ventana asiática
    # ya cerrada (no se actualiza más una vez que empieza Londres).
    asia_high_final = asia_high_running.groupby(tmp["session_day"]).ffill()
    asia_low_final = asia_low_running.groupby(tmp["session_day"]).ffill()

    # ATR de referencia: el último ATR calculado al final de la ventana asiática.
    atr_at_asia_end = tmp["atr"].where(tmp["is_asia"])
    atr_asia_running = atr_at_asia_end.groupby(tmp["session_day"]).ffill()

    r_asia = asia_high_final - asia_low_final

    out = pd.DataFrame(
        {
            "session_day": tmp["session_day"],
            "is_london_window": tmp["is_london_window"],
            "asia_high": asia_high_final,
            "asia_low": asia_low_final,
            "r_asia": r_asia,
            "atr_ref": atr_asia_running,
            "atr": atr,
        },
        index=df.index,
    )
    return out


def indicators(df, atr_n, k_rango, stop_atr, h_asia_ini, h_lon_fin):
    ctx = _session_context(df, atr_n, h_asia_ini, h_lon_fin)

    rango_estrecho = ctx["r_asia"] < (k_rango * ctx["atr_ref"])
    ruptura_nivel = ctx["asia_high"]

    out = pd.DataFrame(
        {
            "asia_high": ctx["asia_high"],
            "asia_low": ctx["asia_low"],
            "r_asia": ctx["r_asia"],
            "atr_ref": ctx["atr_ref"],
            "atr": ctx["atr"],
            "rango_estrecho": rango_estrecho.astype(float),
            "ruptura_nivel": ruptura_nivel,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, k_rango, stop_atr, h_asia_ini, h_lon_fin):
    ctx = _session_context(df, atr_n, h_asia_ini, h_lon_fin)
    ind = indicators(df, atr_n, k_rango, stop_atr, h_asia_ini, h_lon_fin)

    close = df["close"]
    high = df["high"]

    rango_estrecho = ind["rango_estrecho"] > 0.5
    is_london_window = ctx["is_london_window"]
    ruptura = close > ind["ruptura_nivel"]

    condicion_entrada = rango_estrecho & is_london_window & ruptura & ind["ruptura_nivel"].notna() & ind["atr_ref"].notna()

    # Una sola entrada por día de sesión: la primera barra que cumple la condición.
    session_day = ctx["session_day"]
    ya_disparado = condicion_entrada.groupby(session_day).cumsum()
    primera_vez = condicion_entrada & (ya_disparado == 1)

    entries = primera_vez.fillna(False)
    entries = entries.reindex(df.index, fill_value=False)

    # --- Salidas ---
    n = len(df)
    exits = pd.Series(False, index=df.index)

    hours = df.index.hour
    h_cierre = 16  # cierre de la ventana de continuación (~16:00 UTC)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    high_vals = high.to_numpy()
    atr_vals = ind["atr"].to_numpy()
    hours_vals = hours.to_numpy()
    session_vals = session_day.to_numpy()

    for i in entry_idx:
        atr_at_entry = atr_vals[i]
        if not np.isfinite(atr_at_entry):
            atr_at_entry = 0.0
        max_price = high_vals[i]
        exit_i = None
        for j in range(i + 1, n):
            if session_vals[j] != session_vals[i]:
                # cambio de sesión sin haber cerrado antes: forzar cierre en la última barra previa
                exit_i = j - 1
                break
            if high_vals[j] > max_price:
                max_price = high_vals[j]
            trailing_stop = max_price - stop_atr * atr_at_entry
            if close_vals[j] < trailing_stop:
                exit_i = j
                break
            if hours_vals[j] >= h_cierre:
                exit_i = j
                break
        if exit_i is None:
            exit_i = n - 1
        exits.iloc[exit_i] = True

    return entries, exits