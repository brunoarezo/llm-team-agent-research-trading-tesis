import pandas as pd
import numpy as np

# Ventana horaria de baja profundidad (horario del servidor), fija por
# construcción de la idea (tramo asiático / pre-Londres), no es un parámetro
# libre porque no admite optimización de "cuándo hay poca profundidad": es
# una propiedad estructural del mercado, igual que el instrumento o el
# timeframe.
SESSION_START_HOUR = 0
SESSION_END_HOUR = 6

PARAM_SPACE = {
    "disp_n": (5, 40, "int"),
    "atr_n": (5, 30, "int"),
    "k_disp": (0.5, 4.0, "float"),
    "ma_larga": (50, 300, "int"),
    "hold_bars": (4, 48, "int"),
}


def indicators(df, disp_n, atr_n, k_disp, ma_larga, hold_bars):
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

    displacement = (close - close.shift(disp_n)) / atr

    # MA de estructura calculada solo con barras ya cerradas antes de la
    # barra actual (shift adicional de 1 sobre la media).
    ma_larga_line = close.rolling(ma_larga, min_periods=ma_larga).mean().shift(1)

    atr_ratio = atr / close
    atr_ratio_pct90 = atr_ratio.rolling(500, min_periods=atr_n).quantile(0.9)

    recovery_level = close.shift(disp_n)
    stop_level = close.shift(1).rolling(atr_n, min_periods=atr_n).min()

    out = pd.DataFrame(
        {
            "atr": atr,
            "displacement": displacement,
            "ma_larga": ma_larga_line,
            "atr_ratio": atr_ratio,
            "atr_ratio_pct90": atr_ratio_pct90,
            "recovery_level": recovery_level,
            "stop_level": stop_level,
        },
        index=df.index,
    )
    # k_disp y hold_bars no generan una serie continua propia: k_disp es el
    # umbral que se aplica sobre `displacement` y hold_bars gobierna el
    # horizonte de salida; ambos se usan en generate_signals.
    return out


def generate_signals(df, disp_n, atr_n, k_disp, ma_larga, hold_bars):
    ind = indicators(df, disp_n, atr_n, k_disp, ma_larga, hold_bars)
    close = df["close"]

    hours = df.index.hour
    session_mask = pd.Series(
        (hours >= SESSION_START_HOUR) & (hours <= SESSION_END_HOUR),
        index=df.index,
    )

    cond_disp = ind["displacement"] < -k_disp
    cond_structure = close > ind["ma_larga"]
    cond_vol = ind["atr_ratio"] <= ind["atr_ratio_pct90"]

    entries_raw = (session_mask & cond_disp & cond_structure & cond_vol).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    recovery_level = ind["recovery_level"].to_numpy()
    stop_level = ind["stop_level"].to_numpy()
    close_vals = close.to_numpy()
    entries_raw_vals = entries_raw.to_numpy()

    in_position = False
    bars_held = 0
    recovery_ref = np.nan
    stop_ref = np.nan

    for i in range(n):
        if not in_position:
            if entries_raw_vals[i]:
                rec = recovery_level[i]
                stp = stop_level[i]
                if not np.isnan(rec) and not np.isnan(stp):
                    entries.iloc[i] = True
                    in_position = True
                    bars_held = 0
                    recovery_ref = rec
                    stop_ref = stp
        else:
            bars_held += 1
            c = close_vals[i]
            cond_time = bars_held >= hold_bars
            cond_recover = c >= recovery_ref
            cond_stop = c < stop_ref
            if cond_time or cond_recover or cond_stop:
                exits.iloc[i] = True
                in_position = False

    return entries, exits