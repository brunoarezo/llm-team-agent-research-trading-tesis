import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "tk_thr": (0.05, 1.0, "float"),      # umbral (%) de retorno de la sesión de Tokio para considerar "yen fuerte"
    "range_mult": (0.5, 3.0, "float"),   # múltiplo del ATR20 de sesiones asiáticas para descartar shocks
    "hold_bars": (2, 24, "int"),         # barras máximas en posición
    "stop_atr": (0.5, 4.0, "float"),     # múltiplo del ATR14 para el stop
}

# Ventana horaria de la sesión asiática (Tokio) en horas del índice (se asume UTC).
ASIAN_START_HOUR = 0
ASIAN_END_HOUR = 6  # primera barra tras el cierre de Tokio -> entra en el solapamiento Tokio-Londres


def _session_frame(df):
    """Agrega, por día calendario, los datos de la sesión asiática (barras horarias)."""
    hour = df.index.hour
    day = pd.Series(df.index.normalize(), index=df.index)

    is_asian = (hour >= ASIAN_START_HOUR) & (hour < ASIAN_END_HOUR)

    tmp = pd.DataFrame(
        {
            "day": day,
            "open": df["open"],
            "high": df["high"],
            "low": df["low"],
            "close": df["close"],
        },
        index=df.index,
    )
    asian = tmp[is_asian]

    grp = asian.groupby("day")
    session_open = grp["open"].first()
    session_close = grp["close"].last()
    session_high = grp["high"].max()
    session_low = grp["low"].min()

    r_tk = session_close / session_open - 1.0
    session_range = session_high - session_low

    session_df = pd.DataFrame({"r_tk": r_tk, "session_range": session_range})
    return session_df, day, hour


def indicators(df, tk_thr, range_mult, hold_bars, stop_atr):
    session_df, day, hour = _session_frame(df)

    # ATR(20) de rangos de sesiones asiáticas previas (excluye la sesión actual -> shift(1)).
    atr20_asian_daily = (
        session_df["session_range"].rolling(20, min_periods=20).mean().shift(1)
    )
    session_df = session_df.assign(atr20_asian=atr20_asian_daily)

    is_entry_hour = hour == ASIAN_END_HOUR

    r_tk_bar = pd.Series(np.nan, index=df.index)
    session_range_bar = pd.Series(np.nan, index=df.index)
    atr20_asian_bar = pd.Series(np.nan, index=df.index)

    # Solo se materializan los valores de sesión en la barra de entrada (justo tras el
    # cierre de Tokio), que es el único momento en que la estrategia los necesita.
    r_tk_bar[is_entry_hour] = day[is_entry_hour].map(session_df["r_tk"])
    session_range_bar[is_entry_hour] = day[is_entry_hour].map(session_df["session_range"])
    atr20_asian_bar[is_entry_hour] = day[is_entry_hour].map(session_df["atr20_asian"])

    # ATR(14) causal sobre las barras horarias, para el stop de salida.
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()

    out = pd.DataFrame(
        {
            "r_tk": r_tk_bar,
            "session_range": session_range_bar,
            "atr20_asian": atr20_asian_bar,
            "atr14": atr14,
            "hour": pd.Series(hour, index=df.index),
        },
        index=df.index,
    )
    return out


def generate_signals(df, tk_thr, range_mult, hold_bars, stop_atr):
    ind = indicators(df, tk_thr, range_mult, hold_bars, stop_atr)

    tk_thr_frac = tk_thr / 100.0

    is_entry_hour = ind["hour"] == ASIAN_END_HOUR
    weak_yen_session = ind["r_tk"] <= -tk_thr_frac
    no_shock = ind["session_range"] <= (range_mult * ind["atr20_asian"])
    valid_data = (
        ind["r_tk"].notna()
        & ind["session_range"].notna()
        & ind["atr20_asian"].notna()
        & ind["atr14"].notna()
    )

    raw_entries = is_entry_hour & weak_yen_session & no_shock & valid_data
    raw_entries = raw_entries.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].to_numpy()
    atr14_vals = ind["atr14"].to_numpy()
    raw_entries_vals = raw_entries.to_numpy()

    in_position = False
    entry_price = np.nan
    atr_at_entry = np.nan
    bars_in_trade = 0

    for i in range(n):
        was_in_position = in_position

        if in_position:
            bars_in_trade += 1
            stop_level = entry_price - stop_atr * atr_at_entry
            hit_stop = close[i] <= stop_level
            hit_time = bars_in_trade >= hold_bars
            if hit_stop or hit_time:
                exits.iloc[i] = True
                in_position = False

        if (not was_in_position) and raw_entries_vals[i]:
            entries.iloc[i] = True
            in_position = True
            entry_price = close[i]
            atr_at_entry = atr14_vals[i]
            bars_in_trade = 0

    return entries, exits