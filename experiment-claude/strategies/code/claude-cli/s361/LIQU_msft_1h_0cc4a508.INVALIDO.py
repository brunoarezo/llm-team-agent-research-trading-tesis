import pandas as pd
import numpy as np

PARAM_SPACE = {
    "q": (0.10, 0.40, "float"),
    "k": (0.5, 3.0, "float"),
    "n_sessions": (5, 30, "int"),
    "hold_bars": (1, 5, "int"),
}


def _daily_stats(df, n_sessions):
    """Agrega estadisticos por sesion (dia) usando solo barras ya cerradas
    de cada dia. No se usa shift(-n) ni ninguna ventana centrada."""
    day_key = pd.Series(df.index.date, index=df.index)

    g = df.groupby(day_key)
    daily_high = g["high"].max()
    daily_low = g["low"].min()
    daily_close = g["close"].last()
    daily_vol = g["volume"].last()

    daily = pd.DataFrame({
        "high": daily_high,
        "low": daily_low,
        "close": daily_close,
        "vol": daily_vol,
    })
    daily["range"] = daily["high"] - daily["low"]
    daily["ret"] = daily["close"].pct_change()

    # desviacion tipica del retorno de la ultima barra, usando SOLO
    # las n_sessions sesiones previas (shift(1) antes del rolling).
    daily["ret_std_prev"] = daily["ret"].shift(1).rolling(
        n_sessions, min_periods=n_sessions
    ).std()

    # media de volumen de la ultima barra sobre las n_sessions sesiones
    # (incluye la sesion propia, estadistico ya cerrado al final del dia).
    daily["vol_mean"] = daily["vol"].rolling(
        n_sessions, min_periods=n_sessions
    ).mean()

    return daily, day_key


def indicators(df, q, k, n_sessions, hold_bars):
    daily, day_key = _daily_stats(df, n_sessions)

    close_pos = (daily["close"] - daily["low"]) / daily["range"].replace(0, np.nan)
    ret_z = daily["ret"].abs() / daily["ret_std_prev"].replace(0, np.nan)
    vol_ratio = daily["vol"] / daily["vol_mean"].replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["day_close_pos"] = day_key.map(close_pos)
    out["day_ret"] = day_key.map(daily["ret"])
    out["day_ret_z"] = day_key.map(ret_z)
    out["day_vol_ratio"] = day_key.map(vol_ratio)
    # posicion intradia causal del cierre dentro del rango acumulado del dia
    run_high = df.groupby(day_key)["high"].cummax()
    run_low = df.groupby(day_key)["low"].cummin()
    out["intraday_close_pos"] = (df["close"] - run_low) / (run_high - run_low).replace(0, np.nan)
    out["hold_bars"] = float(hold_bars)
    return out


def generate_signals(df, q, k, n_sessions, hold_bars):
    daily, day_key = _daily_stats(df, n_sessions)

    cond_a = daily["close"] < (daily["low"] + q * daily["range"])
    cond_b = (daily["ret"] < 0) & (daily["ret"].abs() > k * daily["ret_std_prev"])
    cond_c = daily["vol"] > daily["vol_mean"]

    signal_day = (cond_a & cond_b & cond_c).fillna(False)

    # la senal detectada al cierre del dia E solo puede ejecutarse en la
    # primera barra del dia siguiente D (shift(1) hacia adelante, no hay
    # informacion futura: se usa el dia YA cerrado).
    signal_next_day = signal_day.shift(1).fillna(False)

    is_first_bar = (day_key != day_key.shift(1)).fillna(True)

    mapped_signal = day_key.map(signal_next_day).fillna(False).astype(bool)

    entries = (is_first_bar & mapped_signal).astype(bool)
    entries.index = df.index

    # salida forzada tras hold_bars barras desde la entrada (al reabrir la
    # sesion siguiente), usando shift positivo (pasado -> presente).
    exits = entries.shift(hold_bars).fillna(False).astype(bool)

    return entries, exits