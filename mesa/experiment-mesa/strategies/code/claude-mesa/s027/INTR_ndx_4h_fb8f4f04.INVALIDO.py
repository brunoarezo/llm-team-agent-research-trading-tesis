import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_manana": (0.1, 1.5, "float"),
    "clv_min": (0.4, 0.75, "float"),
    "hold": (3, 5, "int"),
}

BARS_PER_DAY = 6          # ndx 4h -> barras 00,04,08,12,16,20
DECISION_HOUR = 16        # barra de la manana de contado (NY 09:00-13:00)
ENTRY_HOUR = 20           # barra siguiente, operable
EXCLUDED_HOUR = 0         # barra de las 00:00 nunca opera
SCALE_WINDOW = 30


def _hour_of(df):
    return df.index.hour


def indicators(df, k_manana, clv_min, hold):
    hours = _hour_of(df)
    is_operable = hours != EXCLUDED_HOUR
    is_decision = hours == DECISION_HOUR

    log_ret = np.log(df["close"] / df["close"].shift(1))

    # escala: media de |log_ret| de las 30 barras operables anteriores,
    # ventana terminada en la barra previa a la de decision (sin solape)
    abs_ret_operable = log_ret.abs().where(is_operable)
    scale = abs_ret_operable.shift(1).rolling(SCALE_WINDOW, min_periods=SCALE_WINDOW).mean()

    rng = df["high"] - df["low"]
    clv = (df["close"] - df["low"]) / rng.replace(0, np.nan)

    morning_ret = log_ret.where(is_decision)
    morning_clv = clv.where(is_decision)
    morning_low = df["low"].where(is_decision)

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["scale"] = scale
    out["clv"] = clv
    out["morning_ret"] = morning_ret
    out["morning_clv"] = morning_clv
    out["morning_low"] = morning_low
    out["morning_ret_scaled"] = morning_ret / scale
    out["is_decision"] = is_decision
    out["is_operable"] = is_operable
    return out


def generate_signals(df, k_manana, clv_min, hold):
    ind = indicators(df, k_manana, clv_min, hold)
    hours = _hour_of(df)
    is_operable = pd.Series(hours != EXCLUDED_HOUR, index=df.index)
    is_decision = pd.Series(hours == DECISION_HOUR, index=df.index)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    scale = ind["scale"]
    morning_ret = ind["log_ret"]
    clv = ind["clv"]
    morning_low = df["low"]

    decision_ok = (
        is_decision
        & scale.notna()
        & (morning_ret >= k_manana * scale)
        & (clv >= clv_min)
    )

    # indices operables, en orden, para saltar la barra 00:00
    operable_idx = np.flatnonzero(is_operable.to_numpy())
    pos_in_operable = {idx: i for i, idx in enumerate(operable_idx)}

    in_position = False
    entry_pos = None
    invalid_level = None
    exit_target_pos = None

    for i in range(n):
        if not is_operable.iloc[i]:
            continue

        op_i = pos_in_operable[i]

        if in_position:
            # condicion de invalidacion: cierre de barra actual cae por
            # debajo del minimo de la barra disparadora -> salida en la
            # APERTURA de la barra operable SIGUIENTE
            closed_below = df["close"].iloc[i] < invalid_level
            reached_hold = op_i >= exit_target_pos

            if closed_below or reached_hold:
                # buscar siguiente barra operable para marcar la salida
                next_op_pos = op_i + 1
                if next_op_pos < len(operable_idx):
                    exit_idx = operable_idx[next_op_pos]
                    exits.iloc[exit_idx] = True
                in_position = False
                entry_pos = None
                invalid_level = None
                exit_target_pos = None
                continue

        else:
            # evaluar entrada: barra decision fue la barra anterior (16),
            # entrada se marca en esta barra (20) si es operable y sigue
            # inmediatamente a una barra de decision valida
            if i > 0 and is_decision.iloc[i - 1] and decision_ok.iloc[i - 1]:
                entries.iloc[i] = True
                in_position = True
                entry_pos = op_i
                invalid_level = morning_low.iloc[i - 1]
                exit_target_pos = op_i + hold

    return entries, exits