import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_len": (10, 80, "int"),
    "div_mult": (1.0, 3.5, "float"),
    "tick_pct": (0.4, 1.0, "float"),
    "vol_ma": (10, 80, "int"),
    "rev_frac": (0.3, 0.9, "float"),
}


def _log_ret(close):
    return np.log(close / close.shift(1))


def indicators(df_a, df_b, vol_len, div_mult, tick_pct, vol_ma, rev_frac):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx]
    b = df_b.loc[idx]

    ret_a = _log_ret(a["close"])
    ret_b = _log_ret(b["close"])

    # d = ret(ndx) - ret(sp500) -> a = ndx, b = sp500 (ver generate_signals)
    d = ret_a - ret_b

    vol_len_i = int(vol_len)
    vol_ma_i = int(vol_ma)

    # desviacion tipica de d sobre vol_len barras anteriores, excluyendo la actual
    d_std = d.shift(1).rolling(vol_len_i, min_periods=vol_len_i).std()

    # actividad de tics (volumen) de ndx (a) relativa a su media movil
    vol_a_ma = a["volume"].shift(1).rolling(vol_ma_i, min_periods=vol_ma_i).mean()
    vol_a_ratio = a["volume"] / vol_a_ma

    out = pd.DataFrame(index=idx)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["d"] = d
    out["d_std"] = d_std
    out["z"] = d / d_std
    out["vol_a_ma"] = vol_a_ma
    out["vol_a_ratio"] = vol_a_ratio
    out["low_tick_activity"] = vol_a_ratio < tick_pct
    out["cheap"] = (d < -div_mult * d_std) & out["low_tick_activity"]
    out["expensive"] = (d > div_mult * d_std) & out["low_tick_activity"]
    return out


def generate_signals(df_a, df_b, vol_len, div_mult, tick_pct, vol_ma, rev_frac):
    # Convencion: df_a = ndx, df_b = sp500
    ind = indicators(df_a, df_b, vol_len, div_mult, tick_pct, vol_ma, rev_frac)
    idx = ind.index

    d = ind["d"]
    cheap = ind["cheap"].fillna(False)
    expensive = ind["expensive"].fillna(False)

    n = len(idx)
    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    hold_max = int(vol_len)  # ventana de mantenimiento ligada a vol_len no es libre extra;
    # en su lugar usamos un limite fijo basado en vol_ma para no crear parametro adicional.
    hold_max = max(5, int(vol_ma))

    d_vals = d.values
    cheap_vals = cheap.values
    expensive_vals = expensive.values

    position = 0  # 0 = plano, 1 = largo spread (comprar ndx/vender sp500), -1 = corto spread
    entry_d_abs = 0.0
    cum_rev = 0.0
    bars_held = 0

    for i in range(n):
        di = d_vals[i]
        if np.isnan(di):
            if position != 0:
                bars_held += 1
            continue

        if position == 0:
            if cheap_vals[i]:
                entries_long[idx[i]] = True
                position = 1
                entry_d_abs = -di  # magnitud positiva de la divergencia inicial (d negativo)
                cum_rev = 0.0
                bars_held = 0
            elif expensive_vals[i]:
                entries_short[idx[i]] = True
                position = -1
                entry_d_abs = di  # magnitud positiva de la divergencia inicial (d positivo)
                cum_rev = 0.0
                bars_held = 0
        else:
            bars_held += 1
            if position == 1:
                # recuperacion: la suma acumulada de d desde la entrada debe volverse positiva
                cum_rev += di
                recovered = cum_rev >= rev_frac * entry_d_abs if entry_d_abs > 0 else False
                if recovered or bars_held >= hold_max:
                    exits_long[idx[i]] = True
                    position = 0
                    entry_d_abs = 0.0
                    cum_rev = 0.0
                    bars_held = 0
            elif position == -1:
                cum_rev += -di
                recovered = cum_rev >= rev_frac * entry_d_abs if entry_d_abs > 0 else False
                if recovered or bars_held >= hold_max:
                    exits_short[idx[i]] = True
                    position = 0
                    entry_d_abs = 0.0
                    cum_rev = 0.0
                    bars_held = 0

    return entries_long, exits_long, entries_short, exits_short