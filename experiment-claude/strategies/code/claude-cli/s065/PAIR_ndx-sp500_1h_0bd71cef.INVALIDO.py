import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana_vol": (10, 100, "int"),
    "k": (0.5, 3.0, "float"),
    "hold_bars": (5, 60, "int"),
    "hora_cierre": (0, 23, "int"),
}


def _preparar(df_a, df_b, ventana_vol, k, hora_cierre):
    """Calcula las series continuas comunes usadas por indicators y generate_signals."""
    idx = df_a.index.intersection(df_b.index).sort_values()
    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)

    ret_a = close_a / close_a.shift(1) - 1.0
    ret_b = close_b / close_b.shift(1) - 1.0

    div = ret_a - ret_b
    std_div = div.rolling(window=ventana_vol, min_periods=ventana_vol).std()

    # z-score del retorno diferencial. std_div == 0 -> NaN para evitar división por cero.
    std_div_safe = std_div.replace(0.0, np.nan)
    z = div / std_div_safe

    upper_band = k * std_div
    lower_band = -k * std_div

    # Hora propia de la barra actual (atributo contemporáneo, no requiere ver el futuro):
    # se usa como proxy fijo de la última barra horaria de la sesión de contado de EE.UU.
    is_session_close = pd.Series(idx.hour == hora_cierre, index=idx)

    valid_ret = ret_a.notna() & ret_b.notna()
    sign_diff = (np.sign(ret_a) != np.sign(ret_b)) & valid_ret

    return idx, ret_a, ret_b, div, std_div, z, upper_band, lower_band, is_session_close, sign_diff


def indicators(df_a, df_b, ventana_vol, k, hold_bars, hora_cierre):
    idx, ret_a, ret_b, div, std_div, z, upper_band, lower_band, is_session_close, sign_diff = _preparar(
        df_a, df_b, ventana_vol, k, hora_cierre
    )

    out = pd.DataFrame(
        {
            "ret_a": ret_a,
            "ret_b": ret_b,
            "div": div,
            "std_div": std_div,
            "z": z,
            "upper_band": upper_band,
            "lower_band": lower_band,
            "is_session_close": is_session_close,
            "sign_diff": sign_diff,
        },
        index=idx,
    )
    return out.reindex(df_a.index)


def generate_signals(df_a, df_b, ventana_vol, k, hold_bars, hora_cierre):
    idx, ret_a, ret_b, div, std_div, z, upper_band, lower_band, is_session_close, sign_diff = _preparar(
        df_a, df_b, ventana_vol, k, hora_cierre
    )

    cond_barato = (is_session_close & sign_diff & (div < lower_band)).fillna(False)
    cond_caro = (is_session_close & sign_diff & (div > upper_band)).fillna(False)

    # La condición se evalúa con la barra ya cerrada; la entrada se ejecuta en la barra siguiente.
    entry_long_sig = cond_barato.shift(1).fillna(False).to_numpy()
    entry_short_sig = cond_caro.shift(1).fillna(False).to_numpy()
    div_vals = div.to_numpy()

    n = len(idx)
    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    entry_i = -1
    cum_div = 0.0

    for i in range(n):
        if position == 0:
            if entry_long_sig[i]:
                position = 1
                entry_i = i
                cum_div = 0.0
                entries_long[i] = True
            elif entry_short_sig[i]:
                position = -1
                entry_i = i
                cum_div = 0.0
                entries_short[i] = True
        else:
            d = div_vals[i]
            if not np.isnan(d):
                cum_div += d
            bars_held = i - entry_i

            if position == 1:
                reverted = cum_div >= 0.0
            else:
                reverted = cum_div <= 0.0

            if reverted or bars_held >= hold_bars:
                if position == 1:
                    exits_long[i] = True
                else:
                    exits_short[i] = True
                position = 0
                entry_i = -1
                cum_div = 0.0

    entries_long = pd.Series(entries_long, index=idx).reindex(df_a.index, fill_value=False)
    exits_long = pd.Series(exits_long, index=idx).reindex(df_a.index, fill_value=False)
    entries_short = pd.Series(entries_short, index=idx).reindex(df_a.index, fill_value=False)
    exits_short = pd.Series(exits_short, index=idx).reindex(df_a.index, fill_value=False)

    return entries_long, exits_long, entries_short, exits_short