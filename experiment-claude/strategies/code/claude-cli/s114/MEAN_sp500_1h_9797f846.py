import pandas as pd
import numpy as np

# Constantes de calendario (no son parámetros de la estrategia: son hechos
# institucionales sobre cuándo abre/cierra la sesión de EE.UU., no un ajuste
# de la lógica de trading). Horas en UTC, aproximación horario de verano US.
US_OPEN_HOUR_UTC = 13   # apertura NYSE ~9:30 ET
US_CLOSE_HOUR_UTC = 20  # cierre NYSE ~16:00 ET

PARAM_SPACE = {
    "k": (0.5, 3.0, "float"),          # umbral de caída fuera de EE.UU., en múltiplos de ATR
    "atr_n": (5, 30, "int"),           # periodo del ATR
    "ma_regime": (20, 200, "int"),     # periodo de la SMA de régimen alcista
    "hold_bars": (1, 12, "int"),       # barras de mantenimiento fijo tras la entrada
    "stop_atr": (0.5, 4.0, "float"),   # stop de protección, en múltiplos de ATR
}


def indicators(df, k, atr_n, ma_regime, hold_bars, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    sma_regime = close.rolling(ma_regime, min_periods=ma_regime).mean()

    hour = pd.Series(df.index.hour, index=df.index)

    # Precio de cierre de la última barra de cierre de sesión US ya conocida
    # (ffill solo usa información pasada, nunca futura).
    us_close_price = close.where(hour == US_CLOSE_HOUR_UTC)
    last_us_close = us_close_price.ffill()

    # Hueco acumulado (en precio) desde ese cierre US hasta la barra actual.
    gap = close - last_us_close
    gap_threshold = -k * atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["sma_regime"] = sma_regime
    out["last_us_close"] = last_us_close
    out["gap"] = gap
    out["gap_threshold"] = gap_threshold
    out["hour"] = hour
    return out


def generate_signals(df, k, atr_n, ma_regime, hold_bars, stop_atr):
    ind = indicators(df, k, atr_n, ma_regime, hold_bars, stop_atr)
    close = df["close"]

    pre_open_hour = (US_OPEN_HOUR_UTC - 1) % 24
    is_pre_open = ind["hour"] == pre_open_hour

    valid = ind["atr"].notna() & ind["sma_regime"].notna() & ind["last_us_close"].notna()
    cond_gap = ind["gap"] < ind["gap_threshold"]
    cond_regime = close > ind["sma_regime"]

    entries = (is_pre_open & cond_gap & cond_regime & valid).fillna(False)

    exits = pd.Series(False, index=df.index)
    n = len(df)
    close_values = close.values
    atr_values = ind["atr"].values

    entry_positions = np.where(entries.values)[0]
    for pos in entry_positions:
        entry_price = close_values[pos]
        entry_atr = atr_values[pos]
        stop_level = entry_price - stop_atr * entry_atr

        end_search = min(pos + hold_bars, n - 1)
        exit_pos = end_search
        for j in range(pos + 1, end_search + 1):
            if close_values[j] < stop_level:
                exit_pos = j
                break

        exits.iloc[exit_pos] = True

    return entries, exits