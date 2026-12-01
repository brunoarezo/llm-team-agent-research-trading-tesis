import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Estrategia: Prima de riesgo de volatilidad en XAUUSD 4h
# Compra tras una expansion brusca del rango realizado a la baja (liquidacion
# forzada de apalancados / sistemas de volatilidad objetivo) siempre que la
# estructura de largo plazo (precio por encima de su media movil lenta) siga
# intacta. Sale en la reversion del rango previo a la entrada, por tiempo
# maximo en posicion, o por stop en multiplos de ATR.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "vol_n": (5, 30, "int"),           # ventana de ATR / retorno acumulado / rango previo
    "expansion_mult": (1.1, 3.5, "float"),  # umbral de expansion de ATR vs su mediana
    "trend_n": (50, 300, "int"),       # ventana de la media movil de estructura de largo plazo
    "hold_max": (5, 60, "int"),        # barras maximas en posicion
    "stop_atr": (1.0, 6.0, "float"),   # stop en multiplos de ATR de entrada
}


def indicators(df, vol_n, expansion_mult, trend_n, hold_max, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(vol_n, min_periods=vol_n).mean()
    atr_median = atr.rolling(100, min_periods=20).median()
    expansion_ratio = atr / atr_median

    cum_return = close / close.shift(vol_n) - 1.0

    ma_trend = close.rolling(trend_n, min_periods=trend_n).mean()
    structure_intact = close - ma_trend  # >0 => estructura de largo plazo intacta

    # maximo movil de las vol_n barras PREVIAS a la barra actual (no incluye la actual)
    prev_range_high = high.shift(1).rolling(vol_n, min_periods=vol_n).max()

    out = pd.DataFrame(
        {
            "atr": atr,
            "atr_median": atr_median,
            "expansion_ratio": expansion_ratio,
            "cum_return": cum_return,
            "ma_trend": ma_trend,
            "structure_intact": structure_intact,
            "prev_range_high": prev_range_high,
        },
        index=df.index,
    )
    return out


def generate_signals(df, vol_n, expansion_mult, trend_n, hold_max, stop_atr):
    ind = indicators(df, vol_n, expansion_mult, trend_n, hold_max, stop_atr)

    close = df["close"].to_numpy()
    high = df["high"].to_numpy()
    atr = ind["atr"].to_numpy()
    expansion_ratio = ind["expansion_ratio"].to_numpy()
    cum_return = ind["cum_return"].to_numpy()
    structure_intact = ind["structure_intact"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    # condicion de entrada bar-a-bar, solo con datos hasta la barra actual (cerrada)
    raw_entry_cond = (
        (expansion_ratio >= expansion_mult)
        & (cum_return < 0.0)
        & (structure_intact > 0.0)
    )
    raw_entry_cond = np.nan_to_num(raw_entry_cond.astype(float), nan=0.0).astype(bool)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    pre_entry_high = np.nan
    bars_in_trade = 0

    for i in range(n):
        if not in_position:
            if i >= vol_n and raw_entry_cond[i] and not np.isnan(atr[i]):
                entries[i] = True
                in_position = True
                entry_price = close[i]
                entry_atr = atr[i]
                pre_entry_high = np.max(high[i - vol_n : i])
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            exit_cond = False

            if not np.isnan(pre_entry_high) and close[i] > pre_entry_high:
                exit_cond = True
            if bars_in_trade >= hold_max:
                exit_cond = True
            if not np.isnan(entry_atr) and close[i] <= entry_price - stop_atr * entry_atr:
                exit_cond = True

            if exit_cond:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                pre_entry_high = np.nan
                bars_in_trade = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits