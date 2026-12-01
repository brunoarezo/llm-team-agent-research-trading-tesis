import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (3, 8, "int"),
    "thr_bps": (8.0, 35.0, "float"),
}


def indicators(df_a, df_b, lookback, thr_bps):
    close_nzd = df_a["close"]
    close_aud = df_b["close"]

    r_nzd = np.log(close_nzd / close_nzd.shift(lookback))
    r_aud = np.log(close_aud / close_aud.shift(lookback))

    d = (r_nzd - r_aud) * 10000.0

    sign_nzd = np.sign(r_nzd)
    sign_aud = np.sign(r_aud)
    common_dollar_shock = (sign_nzd == sign_aud) & (sign_nzd != 0) & (sign_aud != 0)

    out = pd.DataFrame(index=df_a.index)
    out["r_nzd"] = r_nzd
    out["r_aud"] = r_aud
    out["d_bps"] = d
    out["common_dollar_shock"] = common_dollar_shock
    return out


def generate_signals(df_a, df_b, lookback, thr_bps):
    ind = indicators(df_a, df_b, lookback, thr_bps)

    r_nzd = ind["r_nzd"]
    r_aud = ind["r_aud"]
    d = ind["d_bps"]
    common = ind["common_dollar_shock"]

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    valid = d.notna() & r_nzd.notna() & r_aud.notna()

    spread_cheap = valid & common & (r_nzd < 0) & (r_aud < 0) & (d <= -thr_bps)
    spread_rich = valid & common & (r_nzd > 0) & (r_aud > 0) & (d >= thr_bps)

    close_hour_blocked = df_a.index.hour == 0

    in_position = False
    position_side = None  # "long" o "short" del spread
    entry_d_abs = None
    bars_in_trade = 0
    pending_exit = False

    idx = df_a.index

    for i in range(n):
        if not in_position:
            if spread_cheap.iloc[i]:
                entradas_largo.iloc[i] = True
                in_position = True
                position_side = "long"
                entry_d_abs = abs(d.iloc[i])
                bars_in_trade = 0
                pending_exit = False
            elif spread_rich.iloc[i]:
                entradas_corto.iloc[i] = True
                in_position = True
                position_side = "short"
                entry_d_abs = abs(d.iloc[i])
                bars_in_trade = 0
                pending_exit = False
        else:
            bars_in_trade += 1

            retraced = False
            if not np.isnan(d.iloc[i]) and entry_d_abs is not None and entry_d_abs > 0:
                if abs(d.iloc[i]) <= 0.40 * entry_d_abs:
                    retraced = True

            time_stop = bars_in_trade >= 24

            should_exit = retraced or time_stop or pending_exit

            if should_exit:
                if close_hour_blocked[i]:
                    pending_exit = True
                else:
                    if position_side == "long":
                        salidas_largo.iloc[i] = True
                    else:
                        salidas_corto.iloc[i] = True
                    in_position = False
                    position_side = None
                    entry_d_abs = None
                    bars_in_trade = 0
                    pending_exit = False

    entradas_largo = entradas_largo & ~entradas_corto
    entradas_corto = entradas_corto & ~entradas_largo

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto