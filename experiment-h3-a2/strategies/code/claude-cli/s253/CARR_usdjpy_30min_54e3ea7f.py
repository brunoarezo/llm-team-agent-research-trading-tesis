import pandas as pd
import numpy as np

PARAM_SPACE = {
    "mins_antes": (30, 180, "int"),   # minutos antes del corte de swap (22:00 GMT) para la barra de entrada
    "n_lookback": (2, 12, "int"),     # nº de barras cerradas previas usadas para medir la presión de cierre
    "hold_bars": (1, 10, "int"),      # barras a mantener la posición tras el corte de swap
    "tp_pct": (0.1, 2.0, "float"),    # take profit en % sobre el precio de entrada
    "sl_pct": (0.1, 2.0, "float"),    # stop loss en % sobre el precio de entrada
}

_CUTOFF_MINUTE = 22 * 60  # 22:00 GMT, corte de swap para usdjpy


def _bars_before_cutoff(mins_antes):
    # Redondea mins_antes a la rejilla de 30 min para que siempre caiga sobre una barra real
    return max(1, int(round(mins_antes / 30.0)))


def _target_minute_of_day(mins_antes):
    bars_before = _bars_before_cutoff(mins_antes)
    return (_CUTOFF_MINUTE - bars_before * 30) % 1440


def indicators(df, mins_antes, n_lookback, hold_bars, tp_pct, sl_pct):
    close = df["close"]

    minute_of_day = df.index.hour * 60 + df.index.minute
    minute_of_day = pd.Series(minute_of_day, index=df.index)

    target_minute = _target_minute_of_day(mins_antes)
    is_entry_time = (minute_of_day == target_minute).astype(int)

    # Retorno acumulado de las n_lookback barras previas ya cerradas (sin usar la barra actual)
    lookback_return = close.shift(1) / close.shift(1 + n_lookback) - 1.0

    out = pd.DataFrame(index=df.index)
    out["minute_of_day"] = minute_of_day
    out["target_minute"] = target_minute
    out["is_entry_time"] = is_entry_time
    out["lookback_return"] = lookback_return

    return out


def generate_signals(df, mins_antes, n_lookback, hold_bars, tp_pct, sl_pct):
    ind = indicators(df, mins_antes, n_lookback, hold_bars, tp_pct, sl_pct)

    raw_entry = (ind["is_entry_time"] == 1) & (ind["lookback_return"] < 0)

    bars_before = _bars_before_cutoff(mins_antes)
    exit_offset = bars_before + hold_bars  # barras desde la entrada hasta hold_bars después del corte

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    open_ = df["open"].values
    close = df["close"].values
    raw_entry_vals = raw_entry.values

    in_position = False
    entry_price = 0.0
    entry_idx = -1

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            ret = close[i] / entry_price - 1.0
            hit_tp = ret >= (tp_pct / 100.0)
            hit_sl = ret <= -(sl_pct / 100.0)
            time_up = bars_held >= exit_offset
            if hit_tp or hit_sl or time_up:
                exits.iloc[i] = True
                in_position = False

        if (not in_position) and raw_entry_vals[i]:
            entries.iloc[i] = True
            in_position = True
            entry_price = open_[i]
            entry_idx = i

    return entries, exits