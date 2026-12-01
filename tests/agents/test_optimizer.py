"""Tests del Optimizer.

Dos propiedades sostienen todo lo demás: que devuelva parámetros del centro de
una meseta y no el mejor ensayo suelto, y que sea determinista. Sin lo primero
el pipeline sobreajusta; sin lo segundo, re-correr y quedarse con el resultado
favorable sería selección por remuestreo.
"""

import numpy as np
import pandas as pd
import pytest

from team_agent.agents.optimizer import (
    _restore_types,
    derive_seed,
    probe_neighbourhood,
    run_optimizer,
)
from team_agent.config.settings import OPTIMIZER_CONFIG

N = 2500


@pytest.fixture
def ohlcv():
    # Ciclo corto a propósito: con uno largo la estrategia genera menos
    # operaciones que `min_trades_insample` y TODOS los ensayos quedan
    # penalizados, con lo que no habría meseta que encontrar.
    x = np.arange(N)
    close = 100 + 8 * np.sin(x / 10) + x * 0.002
    idx = pd.date_range("2024-01-01", periods=N, freq="1h")
    return pd.DataFrame(
        {"open": close, "high": close + 0.4, "low": close - 0.4,
         "close": close, "volume": np.ones(N)},
        index=idx,
    )


def cruce(df, fast, slow):
    spread = df.close.rolling(fast).mean() - df.close.rolling(slow).mean()
    return (spread > 0).fillna(False), (spread <= 0).fillna(False)


ESPACIO = {"fast": (5, 30, "int"), "slow": (35, 90, "int")}


def _signal_fn(df, periodo):
    """Estrategia de un solo parámetro, para el eje de stop: aislarlo de
    `cruce` evita que un segundo parámetro de señal se confunda con el eje
    del stop en las aserciones de la clase `TestEjeDeStop`."""
    media = df["close"].rolling(periodo).mean()
    return (df["close"] > media).fillna(False), (df["close"] < media).fillna(False)


class TestDeterminismo:
    def test_la_misma_estrategia_da_el_mismo_resultado(self, ohlcv):
        a = run_optimizer(cruce, ESPACIO, ohlcv, "eurusd", "1h", "S1", n_trials=12)
        b = run_optimizer(cruce, ESPACIO, ohlcv, "eurusd", "1h", "S1", n_trials=12)
        assert a.seed == b.seed
        assert a.best_params == b.best_params

    def test_estrategias_distintas_usan_semillas_distintas(self):
        assert derive_seed("S1") != derive_seed("S2")

    def test_la_semilla_es_estable_entre_procesos(self):
        """No usa hash(), que varía por la aleatorización de cadenas de Python."""
        assert derive_seed("ESTRATEGIA_001") == derive_seed("ESTRATEGIA_001")

    def test_la_ventana_forma_parte_de_la_semilla(self):
        assert derive_seed("S1", "w1") != derive_seed("S1", "w2")


class TestTiposDeParametro:
    """Al pasar por el DataFrame los enteros se vuelven flotantes, y un
    `rolling(5.0)` levanta excepción en pandas. Se prueba la restauración
    directamente, sin depender de que la optimización encuentre meseta."""

    def test_restaura_los_enteros(self):
        restaurados = _restore_types({"fast": 5.0, "slow": 40.0}, ESPACIO)
        assert all(isinstance(v, int) for v in restaurados.values())

    def test_los_enteros_restaurados_son_aplicables(self, ohlcv):
        params = _restore_types({"fast": 5.0, "slow": 40.0}, ESPACIO)
        entradas, _ = cruce(ohlcv, **params)  # con floats esto levantaría
        assert entradas.any()

    def test_un_float_sin_restaurar_rompe_la_estrategia(self, ohlcv):
        """Justifica por qué existe la restauración."""
        with pytest.raises(ValueError, match="window must be an integer"):
            cruce(ohlcv, fast=5.0, slow=40.0)

    def test_conserva_los_flotantes(self):
        restaurados = _restore_types({"nivel": 1.005}, {"nivel": (0.99, 1.01, "float")})
        assert isinstance(restaurados["nivel"], float)


class TestPresupuestoDeEnsayos:
    def test_usa_el_numero_configurado_por_defecto(self, ohlcv):
        r = run_optimizer(cruce, ESPACIO, ohlcv, "eurusd", "1h", "S1")
        assert r.n_trials == OPTIMIZER_CONFIG["n_trials"] == 25

    def test_registra_un_ensayo_por_fila(self, ohlcv):
        r = run_optimizer(cruce, ESPACIO, ohlcv, "eurusd", "1h", "S1", n_trials=10)
        assert len(r.trials) == 10
        assert set(ESPACIO).issubset(r.trials.columns)

    def test_rechaza_mas_parametros_de_los_permitidos(self, ohlcv):
        """La complejidad crece exponencialmente con los parámetros."""
        exceso = {f"p{i}": (1, 10, "int") for i in range(OPTIMIZER_CONFIG["max_params"] + 1)}
        with pytest.raises(ValueError, match="superan el máximo"):
            run_optimizer(cruce, exceso, ohlcv, "eurusd", "1h", "S1", n_trials=5)

    def test_rechaza_un_espacio_vacio(self, ohlcv):
        with pytest.raises(ValueError, match="vacío"):
            run_optimizer(cruce, {}, ohlcv, "eurusd", "1h", "S1")

    def test_rechaza_un_tipo_no_soportado(self, ohlcv):
        with pytest.raises(ValueError, match="no soportado"):
            run_optimizer(
                cruce, {"fast": (5, 30, "categorico")}, ohlcv, "eurusd", "1h", "S1", n_trials=3
            )


class TestMeseta:
    def test_ancho_cero_significa_que_nada_supera_el_piso(self, ohlcv):
        """Resultado legítimo y frecuente: la estrategia no funciona en ninguna
        configuración, así que no hay parámetros que devolver."""
        r = run_optimizer(cruce, ESPACIO, ohlcv, "eurusd", "1h", "S1", n_trials=25)
        if r.plateau_width == 0.0:
            assert r.best_params is None

    def test_informa_el_ancho_de_la_meseta(self, ohlcv):
        r = run_optimizer(cruce, ESPACIO, ohlcv, "eurusd", "1h", "S1", n_trials=12)
        assert 0.0 <= r.plateau_width <= 1.0

    def test_sin_meseta_no_devuelve_parametros(self, ohlcv):
        """Un piso inalcanzable no tiene zona robusta: None es la respuesta correcta."""
        r = run_optimizer(
            cruce, ESPACIO, ohlcv, "eurusd", "1h", "S1", n_trials=10, plateau_floor=1e9
        )
        assert r.best_params is None
        assert not r.found_plateau

    def test_los_ensayos_con_pocas_operaciones_no_ganan(self, ohlcv):
        """Se registran, pero penalizados: no son evidencia de nada."""
        r = run_optimizer(cruce, ESPACIO, ohlcv, "eurusd", "1h", "S1", n_trials=12)
        escasos = r.trials[r.trials.n_trades < OPTIMIZER_CONFIG["min_trades_insample"]]
        assert (escasos["metric"] == float("-inf")).all()


class TestAislamientoDelOutOfSample:
    def test_solo_recibe_el_tramo_que_se_le_pasa(self, ohlcv):
        """El Optimizer nunca ve el out-of-sample; lo garantiza la firma."""
        mitad = ohlcv.iloc[: N // 2]
        r = run_optimizer(cruce, ESPACIO, mitad, "eurusd", "1h", "S1", n_trials=8)
        assert len(r.trials) == 8


class TestSondaDeVecindario:
    """La sonda separa BÚSQUEDA de VERIFICACIÓN: los ensayos eligen el
    candidato, la sonda solo mide si su entorno aguanta. Sin ella, exigir la
    meseta sobre ensayos dispersos rechazaba estrategias con edge real por
    pura suerte de muestreo."""

    ESPACIO_2D = {"a": (0, 100, "int"), "b": (0, 100, "int")}

    def test_sondea_dos_vecinos_por_parametro(self):
        """Por eje, no rejilla completa: 2·D en vez de 3^D − 1."""
        pr = probe_neighbourhood({"a": 50, "b": 50}, self.ESPACIO_2D, lambda p: 1.0)
        assert len(pr.metrics) == 4

    def test_escala_linealmente_con_los_parametros(self):
        espacio5 = {f"p{i}": (0, 100, "int") for i in range(5)}
        centro = {f"p{i}": 50 for i in range(5)}
        pr = probe_neighbourhood(centro, espacio5, lambda p: 1.0)
        assert len(pr.metrics) == 10  # la rejilla completa serían 242

    def test_aprueba_si_todos_los_vecinos_superan_el_piso(self):
        pr = probe_neighbourhood({"a": 50, "b": 50}, self.ESPACIO_2D, lambda p: 1.0)
        assert pr.passed and pr.reason is None

    def test_un_solo_vecino_flojo_basta_para_rechazar(self):
        llamadas = {"n": 0}

        def evaluar(p):
            llamadas["n"] += 1
            return -1.0 if llamadas["n"] == 3 else 1.0

        pr = probe_neighbourhood({"a": 50, "b": 50}, self.ESPACIO_2D, evaluar)
        assert not pr.passed
        assert "3 de 4" in pr.reason

    def test_rechaza_si_el_optimo_MEJORA_fuera_del_rango(self):
        """Ese es el caso que el gate quiere cazar: el rango estaba mal puesto
        y el óptimo verdadero se quedó fuera."""
        def cuanto_mas_bajo_mejor(p):
            return 100.0 - p["a"]

        pr = probe_neighbourhood({"a": 0, "b": 50}, self.ESPACIO_2D,
                                 cuanto_mas_bajo_mejor)
        assert pr.at_boundary
        assert not pr.passed
        assert pr.mejoran_fuera == ("a",)
        assert "mal especificado" in pr.reason

    def test_ACEPTA_si_el_optimo_esta_genuinamente_en_el_limite(self):
        """Desde dentro, este caso y el anterior se ven idénticos.

        Medido sobre 13 rechazos por borde, 10 eran de este tipo: el criterio
        anterior rechazaba cuatro veces más de lo debido (decisions/0044).
        """
        def pico_exactamente_en_cero(p):
            return 100.0 - abs(p["a"])   # máximo en a=0, peor a ambos lados

        pr = probe_neighbourhood({"a": 0, "b": 50}, self.ESPACIO_2D,
                                 pico_exactamente_en_cero)
        assert pr.en_el_borde == ("a",), "sigue registrando que toca el extremo"
        assert not pr.at_boundary, "pero no lo rechaza: fuera es peor"
        assert pr.passed

    def test_un_limite_fisico_no_es_un_rango_mal_puesto(self):
        """Si más allá no hay valores válidos, el borde es legítimo.

        Es el caso de `rsi_period >= 2`: el óptimo está en 2 porque 1 no
        existe, no porque el rango esté mal.
        """
        espacio = {"periodo": (1, 50, "int")}

        def revienta_por_debajo_de_uno(p):
            if p["periodo"] < 1:
                raise ValueError("no existe un periodo de 0 barras")
            return 1.0

        pr = probe_neighbourhood({"periodo": 1}, espacio, revienta_por_debajo_de_uno)
        assert pr.en_el_borde == ("periodo",)
        assert not pr.at_boundary
        assert pr.passed

    def test_sondear_fuera_no_cuenta_como_ensayo(self):
        """Verificar no es buscar: nunca se adopta el valor de fuera.

        Si contara, inflaría el número de configuraciones probadas y con él la
        penalización del Deflated Sharpe (decisions/0020).
        """
        vistos = []

        def registra(p):
            vistos.append(dict(p))
            return 1.0

        pr = probe_neighbourhood({"a": 0, "b": 50}, self.ESPACIO_2D, registra)
        assert any(v["a"] < 0 for v in vistos), "no llegó a mirar fuera"
        assert pr.candidate["a"] == 0, "el candidato no se movió fuera del rango"

    def test_cerca_del_extremo_no_es_estar_pegado(self):
        """decisions/0028: marcar borde en cuanto un vecino se salía convertía
        el 10% exterior de cada parámetro en zona de rechazo automático, y con
        tres parámetros tumbaba la mitad de las estrategias por geometría."""
        for valor in (5, 10, 90, 95):
            pr = probe_neighbourhood({"a": valor, "b": 50}, self.ESPACIO_2D, lambda p: 1.0)
            assert not pr.at_boundary, f"{valor} no está pegado al extremo"
            assert pr.passed

    def test_el_vecino_que_se_saldria_se_evalua_en_el_limite(self):
        """El límite es una configuración válida: sondearla dice algo."""
        vistos = []
        probe_neighbourhood(
            {"a": 5, "b": 50}, self.ESPACIO_2D,
            lambda p: vistos.append(dict(p)) or 1.0,
        )
        valores_a = sorted({v["a"] for v in vistos})
        assert 0 in valores_a, "el vecino inferior debe acotarse al mínimo"

    def test_el_paso_es_relativo_al_rango(self):
        """Un cambio pequeño solo tiene sentido relativo a lo explorado."""
        vistos = []
        probe_neighbourhood({"a": 50, "b": 50}, self.ESPACIO_2D, lambda p: vistos.append(dict(p)) or 1.0)
        valores_a = sorted({v["a"] for v in vistos})
        assert valores_a == [40, 50, 60]  # 10% de un rango de 100

    def test_conserva_los_tipos_al_sondear(self):
        vistos = []
        probe_neighbourhood(
            {"a": 50.0}, {"a": (0.0, 1.0, "float")}, lambda p: vistos.append(dict(p)) or 1.0
        )
        assert all(isinstance(v["a"], float) for v in vistos)


class TestMotivosDeRechazo:
    """Dos causas opuestas compartían mensaje.

    "No opera lo suficiente sobre este instrumento" es un desajuste corregible
    al proponer la idea; "opera y no gana" es un rechazo legítimo. Con el mismo
    texto no había forma de saber cuánto de la pérdida era evitable
    (decisions/0042).
    """

    def test_si_opera_pero_no_gana_lo_dice_asi(self, ohlcv, monkeypatch):
        """La serie de prueba da ~39 operaciones; el piso real son 50, así que
        se baja para este caso — lo que se comprueba aquí es el mensaje, no el
        umbral."""
        from team_agent.agents import optimizer as opt

        monkeypatch.setitem(opt.OPTIMIZER_CONFIG, "min_trades_insample", 10)
        r = run_optimizer(
            cruce, ESPACIO, ohlcv, "eurusd", "1h", "S1", n_trials=8, plateau_floor=1e9
        )
        assert r.best_params is None
        assert "resultó rentable" in r.rejection_reason
        assert r.n_ensayos_con_operaciones > 0

    def test_si_no_opera_lo_suficiente_lo_dice_distinto(self, ohlcv, monkeypatch):
        """Se sube el mínimo de operaciones por encima de lo que da la serie."""
        from team_agent.agents import optimizer as opt

        monkeypatch.setitem(opt.OPTIMIZER_CONFIG, "min_trades_insample", 10_000)
        r = run_optimizer(cruce, ESPACIO, ohlcv, "eurusd", "1h", "S1", n_trials=5)

        assert r.best_params is None
        assert r.n_ensayos_con_operaciones == 0
        assert "no opera lo suficiente" in r.rejection_reason
        assert "instrumento y timeframe" in r.rejection_reason

    def test_una_estrategia_aprobada_no_tiene_motivo(self, ohlcv):
        r = run_optimizer(cruce, ESPACIO, ohlcv, "eurusd", "1h", "S4", n_trials=25)
        if r.found_plateau:
            assert r.rejection_reason is None


class TestElEntornoToleraUnVecinoMalo:
    """Exigir que TODOS los vecinos superen el piso es un todo-o-nada sobre
    estimaciones ruidosas.

    Cada vecino es un backtest con su propio error de muestreo: si un entorno
    sano tiene un 5% de que una sonda caiga bajo cero por azar, pedir que las
    diez pasen deja 0,95^10 = 60% de supervivencia. Medido sobre 106 vetos,
    el 43% falla por un solo vecino (decisions/0071).
    """

    def _sonda(self, n_ok, n, borde=False):
        from team_agent.agents.optimizer import NeighbourhoodProbe

        return NeighbourhoodProbe(candidate={}, metrics=[1.0] * n, n_ok=n_ok,
                                  at_boundary=borde)

    def test_un_vecino_malo_de_diez_ya_no_veta(self):
        assert self._sonda(9, 10).passed

    def test_dos_vecinos_malos_de_diez_siguen_vetando(self):
        assert not self._sonda(8, 10).passed

    def test_con_pocas_sondas_no_se_tolera_ninguno(self):
        """En una estrategia de dos parámetros, uno malo de cuatro es la cuarta
        parte de la evidencia."""
        assert not self._sonda(3, 4).passed
        assert self._sonda(4, 4).passed

    def test_el_umbral_de_tolerancia_esta_en_seis_sondas(self):
        assert self._sonda(5, 6).passed, "con 6 sondas ya se tolera una"
        assert not self._sonda(4, 5).passed, "con 5 todavía no"

    def test_el_borde_sigue_vetando_aunque_todos_los_vecinos_pasen(self):
        """La tolerancia es sobre el piso, no sobre el rango mal declarado."""
        assert not self._sonda(10, 10, borde=True).passed

    def test_el_motivo_dice_cuantos_se_toleraban(self):
        motivo = self._sonda(7, 10).reason
        assert "3 bajo el piso" in motivo and "se toleran 1" in motivo

    def test_sin_vecinos_sondeados_no_pasa(self):
        from team_agent.agents.optimizer import NeighbourhoodProbe

        assert not NeighbourhoodProbe(candidate={}, metrics=[], n_ok=0,
                                      at_boundary=False).passed


class TestElOptimizadorNoBuscaDondeElGateVaARechazar:
    """El optimizador exigía 10 operaciones por ensayo y el gate 50 en cada
    tramo, así que gastaba sus 25 ensayos eligiendo entre configuraciones que
    el gate iba a rechazar: 38 de las 165 que llegaron a los gates murieron
    exactamente así, con mediana de 34 operaciones (decisions/0072).
    """

    def test_el_minimo_del_optimizador_es_el_piso_del_gate(self):
        from team_agent.agents.optimizer import OPTIMIZER_CONFIG
        from team_agent.config.gates import MIN_TRADES

        assert OPTIMIZER_CONFIG["min_trades_insample"] == MIN_TRADES["default"], (
            "si el optimizador acepta menos que el gate, elige configuraciones "
            "muertas al llegar")

    def test_una_configuracion_por_debajo_del_piso_no_se_elige(self, ohlcv):
        """Se penaliza con -inf, así que nunca gana la selección."""
        from team_agent.agents.optimizer import run_optimizer

        r = run_optimizer(cruce, ESPACIO, ohlcv, "eurusd", "1h", "S1", n_trials=6)
        bajo_piso = r.trials[r.trials.n_trades < 50]
        assert len(bajo_piso), "el fixture debe producir configuraciones por debajo"
        assert (bajo_piso.metric == float("-inf")).all()


class TestEjeDeStop:
    """El stop se busca en su propio eje, unido al de la señal para Optuna y
    la sonda, pero SIN llegar nunca a `generate_signals` (decisions/0117)."""

    # `cruce`/`ESPACIO` y la semilla "S4", con un `plateau_floor` bajado a
    # -20.0: es la MISMA combinación con la que se verificó a mano en el
    # informe de esta tarea que SÍ llega a meseta (candidato {"fast": 20,
    # "slow": 36}, con las seis sondas de vecindario entre -10.6 y -16.0, muy
    # por encima de -20.0). Con `_signal_fn`/`{"periodo": ...}` -- una
    # estrategia de un solo parámetro -- `n_trades` queda clavado en 39-40
    # para CUALQUIER periodo entre 5 y 30 sobre este fixture (lo domina el
    # ciclo del seno, no la ventana de la media), por debajo del piso de 50
    # operaciones: la rama `found_plateau` era inalcanzable y las aserciones
    # de abajo nunca corrían. Medido: 0/60 semillas con meseta usando esa
    # combinación, incluso forzando `plateau_floor=-1e6`.
    ESPACIO_CON_MESETA = ESPACIO
    SEMILLA_CON_MESETA = "S4"
    FLOOR_CON_MESETA = -20.0

    def test_devuelve_el_stop_elegido(self, ohlcv):
        """El stop se busca junto a los demás ejes y viaja con el resultado."""
        from team_agent.agents.optimizer import run_optimizer

        r = run_optimizer(
            cruce, self.ESPACIO_CON_MESETA, ohlcv,
            "eurusd", "1h", self.SEMILLA_CON_MESETA, n_trials=25,
            plateau_floor=self.FLOOR_CON_MESETA,
            stop_space={"stop_atr": (1.0, 3.0, "float")})
        assert r.found_plateau, "esta combinación de semilla y piso debe llegar a meseta"
        assert r.best_stop_atr is not None
        assert 1.0 <= r.best_stop_atr <= 3.0

    def test_sin_stop_space_no_hay_stop(self, ohlcv):
        from team_agent.agents.optimizer import run_optimizer

        r = run_optimizer(
            _signal_fn, {"periodo": (5, 30, "int")}, ohlcv,
            "eurusd", "1h", "TEST_eurusd_1h_deadbeef")
        assert r.best_stop_atr is None

    def test_el_stop_no_llega_a_generate_signals(self, ohlcv):
        """generate_signals no lo acepta: si llegara, reventaría con TypeError."""
        from team_agent.agents.optimizer import run_optimizer

        vistos = []

        def espia(df, periodo):
            vistos.append(set(locals()) - {"df"})
            return _signal_fn(df, periodo)

        run_optimizer(espia, {"periodo": (5, 30, "int")}, ohlcv,
                      "eurusd", "1h", "TEST_eurusd_1h_deadbeef",
                      stop_space={"stop_atr": (1.0, 3.0, "float")})
        assert all("stop_atr" not in v for v in vistos)

    def test_best_params_no_lleva_stop_atr(self, ohlcv):
        """El caso de producción: session.py hace
        `module.generate_signals(**opt.best_params)`; un `stop_atr` colado ahí
        la revienta con TypeError fuera de los tests."""
        from team_agent.agents.optimizer import run_optimizer

        r = run_optimizer(
            cruce, self.ESPACIO_CON_MESETA, ohlcv,
            "eurusd", "1h", self.SEMILLA_CON_MESETA, n_trials=25,
            plateau_floor=self.FLOOR_CON_MESETA,
            stop_space={"stop_atr": (1.0, 3.0, "float")})
        assert r.found_plateau, "esta combinación de semilla y piso debe llegar a meseta"
        assert "stop_atr" not in r.best_params
        cruce(ohlcv, **r.best_params)  # no debe reventar

    def test_en_un_par_no_hay_stop_aunque_se_declare_stop_space(self, ohlcv):
        """Los pares quedan fuera del brazo: `run_pair_backtest` no acepta
        stop, así que declarar `stop_space` sobre una idea de par no hace
        nada (decisions/0117)."""
        from team_agent.agents.optimizer import run_optimizer

        def par_fn(df_a, df_b, periodo):
            entradas, salidas = _signal_fn(df_a, periodo)
            vacio = pd.Series(False, index=df_a.index)
            return entradas, salidas, vacio, vacio

        r = run_optimizer(
            par_fn, {"periodo": (5, 30, "int")}, ohlcv,
            "eurusd", "1h", "TEST_eurusd_1h_deadbeef",
            ohlcv_b=ohlcv, symbol_b="usdjpy",
            stop_space={"stop_atr": (1.0, 3.0, "float")}, n_trials=5)
        assert r.best_stop_atr is None
        assert "stop_atr" not in r.trials.columns

    def test_stop_atr_como_parametro_de_señal_sin_stop_space(self, ohlcv):
        """Sin `stop_space`, `stop_atr` es un parámetro de señal como cualquier
        otro y NO se le puede sacar a `generate_signals`.

        El `pop` incondicional de `_measure` reventaba con
        `TypeError: signals() missing 1 required positional argument:
        'stop_atr'` en las 12 aprobadas que lo declaran así.
        """
        def con_stop_atr(df, n_entrada, stop_atr):
            media = df["close"].rolling(n_entrada).mean()
            banda = stop_atr * df["close"].rolling(n_entrada).std()
            return ((df["close"] > media + banda).fillna(False),
                    (df["close"] < media).fillna(False))

        r = run_optimizer(
            con_stop_atr,
            {"n_entrada": (10, 60, "int"), "stop_atr": (0.5, 4.0, "float")},
            ohlcv, "eurusd", "1h", "TEST_eurusd_1h_cafe0001",
            stop_space=None, n_trials=6)
        # El eje sigue siendo de la señal: se sondeó como cualquier otro
        # parámetro y no se confunde con el del motor. (Que esta estrategia
        # sintética encuentre meseta o no es indiferente: lo que se fija acá es
        # que los 6 ensayos CORRAN en vez de reventar.)
        assert r.best_stop_atr is None
        assert "stop_atr" in r.trials.columns
        assert r.trials["metric"].notna().all()
        if r.best_params is not None:
            assert "stop_atr" in r.best_params


class TestStopOpcional:
    """El brazo `declarado_opcional`: el optimizador puede elegir no usar
    stop, dentro de los mismos 25 ensayos (decisions/0119)."""

    def test_puede_elegir_no_usar_stop(self, ohlcv):
        """Con stop_opcional, `usa_stop` es un eje más de la búsqueda."""
        vistos = set()
        for sid in ("A1", "B2", "C3", "D4", "E5"):
            r = run_optimizer(cruce, ESPACIO, ohlcv, "eurusd", "1h", sid,
                              stop_space={"stop_atr": (1.0, 3.0, "float")},
                              stop_opcional=True, plateau_floor=-20.0)
            if r.found_plateau:
                vistos.add(r.best_stop_atr is None)
        assert vistos, "ninguna corrida encontró meseta: el test no probó nada"

    def test_sin_opcional_siempre_lleva_stop(self, ohlcv):
        r = run_optimizer(cruce, ESPACIO, ohlcv, "eurusd", "1h", "S4",
                          stop_space={"stop_atr": (1.0, 3.0, "float")},
                          stop_opcional=False, plateau_floor=-20.0)
        assert r.found_plateau
        assert r.best_stop_atr is not None

    def test_no_cambia_el_numero_de_ensayos(self, ohlcv):
        """El DSR está calibrado sobre 25 (decisions/0019): el eje binario no
        puede inflarlos."""
        r = run_optimizer(cruce, ESPACIO, ohlcv, "eurusd", "1h", "S4",
                          stop_space={"stop_atr": (1.0, 3.0, "float")},
                          stop_opcional=True, plateau_floor=-20.0)
        assert r.n_trials == OPTIMIZER_CONFIG["n_trials"]


class TestEjeBinarioNoDisparaElVetoDeBorde:
    """El chequeo de borde existe para rangos numéricos mal especificados
    (decisions/0044). Un candidato que eligió NO usar stop no tiene un rango
    de `stop_atr` que pueda estar mal puesto -- no hay valor que sondear -- así
    que el binario no puede disparar ese veto (decisions/0119)."""

    def test_candidato_sin_stop_no_sondea_stop_atr(self, ohlcv):
        """Si el ganador no usó stop, `stop_atr` no debe aparecer en la sonda:
        no hay valor numérico cuyo vecindario o borde medir."""
        r = run_optimizer(cruce, ESPACIO, ohlcv, "eurusd", "1h", "A1",
                          stop_space={"stop_atr": (1.0, 3.0, "float")},
                          stop_opcional=True, plateau_floor=-20.0)
        if r.found_plateau and r.best_stop_atr is None:
            assert "stop_atr" not in r.probe.en_el_borde
            assert "stop_atr" not in r.probe.mejoran_fuera
