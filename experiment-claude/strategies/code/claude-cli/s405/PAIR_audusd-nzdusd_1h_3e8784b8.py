import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback_bars": (10, 150, "int"),
    "z_len": (60, 600, "int"),
    "z_entrada": (0.8, 3.0, "float"),
    "pct_vol": (50, 95, "int"),
    "hold_max": (10, 150, "int"),
}


def _residual_zscore(df_a, df_b, lookback_bars, z_len):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    ret_a = log_a - log_a.shift(lookback_bars)
    ret_b = log_b - log_b.shift(lookback_bars)

    residual = ret_a - ret_b

    resid_std = residual.rolling(window=z_len, min_periods=z_len).std()

    zscore = residual / resid_std

    return residual, resid_std, zscore


def indicators(df_a, df_b, lookback_bars, z_len, z_entrada, pct_vol, hold_max):
    idx = df_a.index.intersection(df_b.index)
    idx = idx.sort_values()

    a = df_a.loc[idx]
    b = df_b.loc[idx]

    residual, resid_std, zscore = _residual_zscore(a, b, lookback_bars, z_len)

    # percentil histórico de la volatilidad del residuo, calculado solo con
    # datos hasta la barra actual (expanding, nunca mirando al futuro)
    vol_rank = resid_std.expanding(min_periods=z_len).apply(
        lambda x: (pd.Series(x).rank(pct=True).iloc[-1] * 100.0)
        if len(x) > 0 and not np.isnan(x[-1])
        else np.nan,
        raw=True,
    )

    out = pd.DataFrame(index=idx)
    out["residual"] = residual
    out["resid_std"] = resid_std
    out["zscore"] = zscore
    out["vol_rank_pct"] = vol_rank

    return out


def generate_signals(df_a, df_b, lookback_bars, z_len, z_entrada, pct_vol, hold_max):
    ind = indicators(df_a, df_b, lookback_bars, z_len, z_entrada, pct_vol, hold_max)
    idx = ind.index

    zscore = ind["zscore"]
    vol_rank_pct = ind["vol_rank_pct"]

    valid = zscore.notna() & vol_rank_pct.notna()
    regime_ok = valid & (vol_rank_pct < pct_vol)

    n = len(idx)
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = zscore.values
    regime_vals = regime_ok.values

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_trade = 0

    for i in range(n):
        z = z_vals[i]
        reg = regime_vals[i]

        if position == 0:
            if not np.isnan(z) and reg:
                if z < -z_entrada:
                    entradas_largo.iloc[i] = True
                    position = 1
                    bars_in_trade = 0
                elif z > z_entrada:
                    entradas_corto.iloc[i] = True
                    position = -1
                    bars_in_trade = 0
        else:
            bars_in_trade += 1
            crossed_zero = False
            if not np.isnan(z):
                if position == 1 and z >= 0:
                    crossed_zero = True
                elif position == -1 and z <= 0:
                    crossed_zero = True

            time_stop = bars_in_trade >= hold_max

            if crossed_zero or time_stop:
                if position == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                position = 0
                bars_in_trade = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto