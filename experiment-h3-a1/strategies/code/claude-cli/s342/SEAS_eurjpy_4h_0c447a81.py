import pandas as pd
import numpy as np


PARAM_SPACE = {
    "umbral_debilidad": (0.1, 2.0, "float"),
    "n_atr": (5, 30, "int"),
    "tp_atr": (0.5, 4.0, "float"),
    "sl_atr": (0.5, 4.0, "float"),
}


def _atr(df, n_atr):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=int(n_atr), min_periods=int(n_atr)).mean()
    return atr


def _monday_open(df):
    # Clave de semana (año ISO + semana ISO) -> solo usa el timestamp del propio
    # índice, que ya es conocido de antemano; no depende de valores futuros de precio.
    idx = df.index
    iso = idx.isocalendar()
    week_key = iso["year"].astype(np.int64) * 100 + iso["week"].astype(np.int64)
    weekday = idx.weekday  # 0 = lunes

    monday_open_raw = df["open"].where(weekday == 0)
    # ffill DENTRO de cada semana: solo propaga hacia adelante un valor que ya
    # ocurrió (la apertura del lunes), nunca mira barras futuras.
    monday_open = monday_open_raw.groupby(week_key).ffill()
    return monday_open, pd.Series(weekday, index=idx), week_key


def indicators(df, umbral_debilidad, n_atr, tp_atr, sl_atr):
    weekday_vals = df.index.weekday
    weekday = pd.Series(weekday_vals, index=df.index)

    monday_open, _, _ = _monday_open(df)
    atr = _atr(df, n_atr)

    prev_close = df["close"].shift(1)
    prev_atr = atr.shift(1)
    prev_weekday = weekday.shift(1)

    # "Debilidad" solo se evalúa con el cierre de la barra ANTERIOR (ya cerrada,
    # típicamente la última barra del martes) y el ATR calculado hasta esa misma
    # barra anterior. monday_open de la barra actual es igual al de la barra
    # anterior dentro de la misma semana (ffill causal), así que no hay fuga.
    debilidad = (prev_close - monday_open) / prev_atr.replace(0.0, np.nan)

    # Primera barra del miércoles: la barra actual es miércoles y la anterior no
    # lo era (solo usa información pasada vía shift(1), nunca shift(-n)).
    is_wed_first = (weekday == 2) & (prev_weekday != 2)

    out = pd.DataFrame(
        {
            "monday_open": monday_open,
            "atr": atr,
            "prev_close": prev_close,
            "debilidad": debilidad,
            "is_wed_first": is_wed_first.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, umbral_debilidad, n_atr, tp_atr, sl_atr):
    ind = indicators(df, umbral_debilidad, n_atr, tp_atr, sl_atr)

    weekday_vals = df.index.weekday
    weekday = pd.Series(weekday_vals, index=df.index)
    prev_weekday = weekday.shift(1)

    # Disparador de salida "de calendario": primera barra que ya NO es jueves y
    # cuya barra anterior sí lo era. Se construye solo con shift(1) (pasado),
    # nunca con shift(-1), de modo que la salida se ejecuta en cuanto arranca el
    # día siguiente al jueves, sin mirar al futuro.
    exit_day_trigger = (weekday != 3) & (prev_weekday == 3)

    candidate_entry = ind["is_wed_first"].fillna(0).astype(bool) & (
        ind["debilidad"] <= -float(umbral_debilidad)
    ) & ind["debilidad"].notna()

    n = len(df)
    open_ = df["open"].to_numpy()
    high_ = df["high"].to_numpy()
    low_ = df["low"].to_numpy()
    atr_ = ind["atr"].to_numpy()
    cand = candidate_entry.to_numpy()
    exit_trig = exit_day_trigger.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    tp_level = np.nan
    sl_level = np.nan

    for i in range(n):
        if in_position:
            hit_tp = high_[i] >= tp_level
            hit_sl = low_[i] <= sl_level
            day_exit = exit_trig[i]
            if hit_tp or hit_sl or day_exit:
                exits[i] = True
                in_position = False
                tp_level = np.nan
                sl_level = np.nan
        else:
            if cand[i] and not np.isnan(atr_[i]):
                entry_price = open_[i]
                atr_val = atr_[i]
                tp_level = entry_price + float(tp_atr) * atr_val
                sl_level = entry_price - float(sl_atr) * atr_val
                entries[i] = True
                in_position = True

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s