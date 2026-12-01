import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_window": (10, 100, "int"),
    "vol_quantile": (0.1, 0.6, "float"),
    "vol_exit_mult": (1.2, 3.0, "float"),
    "hold_bars": (5, 50, "int"),
}


def indicators(df, vol_window, vol_quantile, vol_exit_mult, hold_bars):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(window=vol_window, min_periods=vol_window).std()

    # Cuantil rodante/expansivo de la propia vol realizada, usando solo pasado,
    # con ventana máxima de 500 barras.
    roll_vol_window = 500
    vol_quantile_threshold = realized_vol.rolling(
        window=roll_vol_window, min_periods=vol_window
    ).quantile(vol_quantile)

    close_mean = close.rolling(window=vol_window, min_periods=vol_window).mean()

    out = pd.DataFrame(index=df.index)
    out["realized_vol"] = realized_vol
    out["vol_quantile_threshold"] = vol_quantile_threshold
    out["close_mean"] = close_mean
    out["vol_exit_mult"] = vol_exit_mult
    out["hold_bars"] = hold_bars
    return out


def generate_signals(df, vol_window, vol_quantile, vol_exit_mult, hold_bars):
    close = df["close"]
    ind = indicators(df, vol_window, vol_quantile, vol_exit_mult, hold_bars)

    realized_vol = ind["realized_vol"]
    vol_threshold = ind["vol_quantile_threshold"]
    close_mean = ind["close_mean"]

    vol_low = realized_vol < vol_threshold
    price_above_mean = close > close_mean

    entries_raw = (vol_low & price_above_mean).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_vol = np.nan

    close_vals = close.values
    close_mean_vals = close_mean.values
    realized_vol_vals = realized_vol.values
    entries_raw_vals = entries_raw.values

    for i in range(n):
        if not in_position:
            if entries_raw_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_vol = realized_vol_vals[i]
        else:
            cur_vol = realized_vol_vals[i]
            cur_close = close_vals[i]
            cur_close_mean = close_mean_vals[i]

            exit_vol_expansion = (
                not np.isnan(cur_vol)
                and not np.isnan(entry_vol)
                and cur_vol > vol_exit_mult * entry_vol
            )
            exit_time = (i - entry_idx) >= hold_bars
            exit_below_mean = (
                not np.isnan(cur_close_mean) and cur_close < cur_close_mean
            )

            if exit_vol_expansion or exit_time or exit_below_mean:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_vol = np.nan
                # Reentrada inmediata en la misma barra si las condiciones siguen vigentes.
                if entries_raw_vals[i]:
                    entries.iloc[i] = True
                    in_position = True
                    entry_idx = i
                    entry_vol = cur_vol

    return entries, exits