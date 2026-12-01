import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour": (12, 20, "int"),
    "week_drop": (0.002, 0.015, "float"),
    "ma_n": (10, 60, "int"),
    "hold_bars": (2, 12, "int"),
    "tp_mult": (0.5, 3.0, "float"),
}


def indicators(df, entry_hour, week_drop, ma_n, hold_bars, tp_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    dow = df.index.dayofweek  # 0=lunes ... 4=viernes
    hour = df.index.hour

    is_friday = pd.Series(dow == 4, index=df.index)
    is_entry_hour = pd.Series(hour == entry_hour, index=df.index)

    # Cierre del lunes de cada semana: última barra cerrada de lunes conocida
    # hasta ese momento (forward-filled solo con datos pasados).
    monday_close_raw = close.where(dow == 0)
    monday_close = monday_close_raw.ffill()

    # Retorno acumulado desde el cierre del lunes hasta la barra actual,
    # usando solo información pasada (sin lookahead).
    week_return = (close - monday_close) / monday_close

    # Media móvil de ma_n barras (solo pasado, sin centrar).
    ma = close.rolling(window=ma_n, min_periods=ma_n).mean()

    # ATR de 24 barras (True Range clásico, sin lookahead).
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr24 = tr.rolling(window=24, min_periods=24).mean()

    out = pd.DataFrame(index=df.index)
    out["week_return"] = week_return
    out["ma"] = ma
    out["atr24"] = atr24
    out["is_friday"] = is_friday.astype(int)
    out["is_entry_hour"] = is_entry_hour.astype(int)
    out["below_ma"] = (close < ma).astype(int)
    out["bearish_week"] = (week_return < -week_drop).astype(int)

    return out


def generate_signals(df, entry_hour, week_drop, ma_n, hold_bars, tp_mult):
    close = df["close"]
    n = len(df)

    ind = indicators(df, entry_hour, week_drop, ma_n, hold_bars, tp_mult)

    setup_bar = (
        (ind["is_friday"] == 1)
        & (ind["is_entry_hour"] == 1)
        & (ind["bearish_week"] == 1)
        & (ind["below_ma"] == 1)
        & ind["ma"].notna()
        & ind["week_return"].notna()
    )

    # La entrada real ocurre en la barra SIGUIENTE al cierre de la barra
    # de señal (apertura de la próxima barra), sin usar datos futuros:
    # la condición se evaluó con la barra ya cerrada.
    entries = pd.Series(False, index=df.index)
    entry_positions = np.where(setup_bar.values)[0] + 1
    entry_positions = entry_positions[entry_positions < n]
    entries.iloc[entry_positions] = True

    exits = pd.Series(False, index=df.index)

    atr24 = ind["atr24"].values
    close_vals = close.values

    for pos in entry_positions:
        entry_price = close_vals[pos]
        atr_at_entry = atr24[pos]

        exit_pos = min(pos + hold_bars, n - 1)

        # Comprobar salida anticipada por take-profit (ATR) recorriendo
        # solo barras posteriores a la entrada, ya cerradas en cada paso.
        tp_hit_pos = None
        if not np.isnan(atr_at_entry):
            tp_level = entry_price + tp_mult * atr_at_entry
            for j in range(pos + 1, exit_pos + 1):
                if close_vals[j] >= tp_level:
                    tp_hit_pos = j
                    break

        final_exit_pos = tp_hit_pos if tp_hit_pos is not None else exit_pos
        exits.iloc[final_exit_pos] = True

    return entries, exits