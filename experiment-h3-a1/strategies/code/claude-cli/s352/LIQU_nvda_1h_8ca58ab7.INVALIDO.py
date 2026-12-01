import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "gap_mult": (0.3, 3.0, "float"),      # tamaño del hueco bajista exigido, en múltiplos de ATR relativo diario
    "atr_window": (5, 30, "int"),         # ventana (en días) para el ATR relativo
    "hold_bars": (1, 6, "int"),           # barras de 1h que se mantiene la posición tras la entrada
    "range_frac": (0.3, 0.7, "float"),    # fracción mínima del rango de la barra de entrada por encima del mínimo
}


def _daily_keys(df):
    # clave de día (fecha) por barra, usada para agrupar sin usar información futura
    return df.index.normalize()


def indicators(df, gap_mult, atr_window, hold_bars, range_frac):
    day = _daily_keys(df)

    # Agregados diarios construidos solo con información ya cerrada de cada día.
    daily_open = df["open"].groupby(day).transform("first")
    daily_high = df["high"].groupby(day).transform("max")
    daily_low = df["low"].groupby(day).transform("min")
    daily_close = df["close"].groupby(day).transform("last")

    # Series a nivel de día (una fila por día) para poder desplazar sin fuga de información intradía.
    g_open = df.groupby(day)["open"].first()
    g_high = df.groupby(day)["high"].max()
    g_low = df.groupby(day)["low"].min()
    g_close = df.groupby(day)["close"].last()

    prev_close = g_close.shift(1)
    tr = pd.concat(
        [
            g_high - g_low,
            (g_high - prev_close).abs(),
            (g_low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # ATR calculado solo con días ya cerrados (shift(1) antes de usarlo en el día d).
    atr = tr.rolling(atr_window, min_periods=atr_window).mean().shift(1)
    atr_rel_daily = atr / prev_close

    gap_daily = g_open / prev_close - 1.0

    # Se vuelve a mapear a nivel de barra (todas las barras del día comparten el valor diario,
    # pero solo se usará en la primera barra de cada día al generar señales).
    day_to_gap = gap_daily.reindex(day).to_numpy()
    day_to_atr_rel = atr_rel_daily.reindex(day).to_numpy()
    day_to_prev_close = prev_close.reindex(day).to_numpy()

    gap = pd.Series(day_to_gap, index=df.index)
    atr_rel = pd.Series(day_to_atr_rel, index=df.index)
    prev_session_close = pd.Series(day_to_prev_close, index=df.index)

    # Posición del cierre dentro del rango de cada barra (indicador continuo, por barra).
    rng = (df["high"] - df["low"]).replace(0.0, np.nan)
    range_pos = (df["close"] - df["low"]) / rng
    range_pos = range_pos.fillna(0.5)

    is_first_bar = day.to_series(index=df.index).ne(day.to_series(index=df.index).shift(1)).fillna(True)

    out = pd.DataFrame(
        {
            "gap": gap,
            "atr_rel": atr_rel,
            "range_pos": range_pos,
            "prev_session_close": prev_session_close,
            "is_first_bar": is_first_bar.astype(float),
            "gap_threshold": -gap_mult * atr_rel,
            "range_frac_threshold": pd.Series(range_frac, index=df.index),
        }
    )
    return out


def generate_signals(df, gap_mult, atr_window, hold_bars, range_frac):
    ind = indicators(df, gap_mult, atr_window, hold_bars, range_frac)

    day = _daily_keys(df)
    day_series = day.to_series(index=df.index)
    is_first_bar = ind["is_first_bar"] > 0.5

    gap_ok = ind["gap"] < (-gap_mult * ind["atr_rel"])
    absorption_ok = ind["range_pos"] > range_frac

    entries = is_first_bar & gap_ok & absorption_ok
    entries = entries.fillna(False)

    exits = pd.Series(False, index=df.index)

    n = len(df)
    pos = np.arange(n)
    day_codes = day_series.to_numpy()
    prev_close_arr = ind["prev_session_close"].to_numpy()
    close_arr = df["close"].to_numpy()

    entry_positions = np.where(entries.to_numpy())[0]

    for e_pos in entry_positions:
        current_day = day_codes[e_pos]
        # último índice de la misma sesión
        same_day_mask = day_codes == current_day
        day_positions = pos[same_day_mask]
        last_pos_of_day = day_positions[-1]

        target_pos = min(e_pos + hold_bars, last_pos_of_day)

        exit_pos = target_pos
        pc = prev_close_arr[e_pos]
        if not np.isnan(pc):
            for p in range(e_pos, target_pos + 1):
                if close_arr[p] > pc:
                    exit_pos = p
                    break

        exits.iloc[exit_pos] = True

    return entries, exits