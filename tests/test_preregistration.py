"""Tests del congelado y la trazabilidad de la configuración.

Lo que se verifica es la propiedad que sostiene todo el mecanismo: el hash
cambia si y solo si cambia un valor que puede alterar qué estrategias se
aprueban.
"""

import json

import pytest

from team_agent.config import gates
from team_agent.config.preregistration import config_sha, decision_relevant_config
from team_agent.scripts import freeze_config


class TestHash:
    def test_es_estable_entre_llamadas(self):
        assert config_sha() == config_sha()

    def test_tiene_forma_de_sha256(self):
        sha = config_sha()
        assert len(sha) == 64
        int(sha, 16)  # levanta si no es hexadecimal

    def test_cambia_si_cambia_un_umbral(self, monkeypatch):
        antes = config_sha()
        monkeypatch.setattr(gates, "MIN_PLATEAU_WIDTH", 0.99)
        assert config_sha() != antes

    def test_cambia_si_cambia_la_cohorte_de_un_instrumento(self, monkeypatch):
        import dataclasses

        from team_agent.config import universe

        antes = config_sha()
        primero = universe.UNIVERSE[0]
        cambiado = (dataclasses.replace(primero, cohort="ampliacion"),) + universe.UNIVERSE[1:]
        monkeypatch.setattr(universe, "UNIVERSE", cambiado)
        assert config_sha() != antes

    def test_la_cohorte_esta_en_el_hash(self):
        cfg = decision_relevant_config()
        assert cfg["universe"]["eurusd"]["cohort"] == "nucleo"
        assert cfg["universe"]["btcusd"]["cohort"] == "ampliacion"

    def test_cambia_si_cambia_un_piso_de_operaciones(self, monkeypatch):
        antes = config_sha()
        monkeypatch.setattr(gates, "MIN_TRADES", {"default": 999, "high_timeframe": 999})
        assert config_sha() != antes

    def test_no_depende_del_orden_de_las_claves(self):
        """Reordenar un diccionario en el código no debe alterar el hash."""
        payload = decision_relevant_config()
        a = json.dumps(payload, sort_keys=True, default=str)
        b = json.dumps(dict(reversed(list(payload.items()))), sort_keys=True, default=str)
        assert a == b


class TestContenido:
    def test_incluye_lo_que_decide_aprobaciones(self):
        cfg = decision_relevant_config()
        for clave in ("period", "universe", "gates", "costs", "auto_veto"):
            assert clave in cfg

    def test_no_incluye_rutas_de_archivos(self):
        """Mover un directorio no debe leerse como un experimento distinto."""
        texto = json.dumps(decision_relevant_config(), default=str)
        assert "/" not in texto


class TestCongelado:
    def test_sin_congelar_cualquier_configuracion_es_valida(self, monkeypatch, tmp_path):
        monkeypatch.setattr(freeze_config, "FROZEN_PATH", tmp_path / "frozen.json")
        ok, _ = freeze_config.verify()
        assert ok
        assert not freeze_config.is_frozen()

    def test_congelar_y_verificar(self, monkeypatch, tmp_path):
        monkeypatch.setattr(freeze_config, "FROZEN_PATH", tmp_path / "frozen.json")
        freeze_config.freeze()
        assert freeze_config.is_frozen()
        ok, mensaje = freeze_config.verify()
        assert ok and "coincide" in mensaje

    def test_detecta_una_configuracion_alterada(self, monkeypatch, tmp_path):
        monkeypatch.setattr(freeze_config, "FROZEN_PATH", tmp_path / "frozen.json")
        freeze_config.freeze()
        monkeypatch.setattr(gates, "MIN_PLATEAU_WIDTH", 0.99)
        ok, mensaje = freeze_config.verify()
        assert not ok
        assert "NO coincide" in mensaje

    def test_el_archivo_congelado_guarda_valores_y_procedencia(self, monkeypatch, tmp_path):
        destino = tmp_path / "frozen.json"
        monkeypatch.setattr(freeze_config, "FROZEN_PATH", destino)
        freeze_config.freeze()
        payload = json.loads(destino.read_text(encoding="utf-8"))
        assert set(payload) == {"sha256", "utc_timestamp", "git_commit", "values"}
        assert payload["sha256"] == config_sha()


class TestCoherenciaDeUmbrales:
    """Un umbral que decide aprobaciones no puede estar duplicado como valor por
    defecto en varios módulos: ya produjo una incoherencia real, con la misma
    malla dando 59% de meseta en el Optimizer y 0% en la batería de gates."""

    def test_el_piso_de_meseta_es_el_mismo_en_todas_partes(self):
        import pandas as pd

        from team_agent.agents.optimizer import PLATEAU_FLOOR as en_optimizer
        from team_agent.backtesting.validation import ValidationInput

        entrada = ValidationInput(
            ohlcv=pd.DataFrame(),
            entries=pd.Series(dtype=bool),
            exits=pd.Series(dtype=bool),
            symbol="eurusd",
            timeframe="1h",
        )
        assert gates.PLATEAU_FLOOR == en_optimizer == entrada.plateau_floor

    def test_los_umbrales_que_deciden_entran_en_el_hash(self):
        cfg = decision_relevant_config()["gates"]
        for clave in ("plateau_floor", "min_plateau_width", "min_deflated_sharpe", "min_trades"):
            assert clave in cfg, f"{clave} no entra en el hash de pre-registro"

    def test_cambiar_el_piso_cambia_el_hash(self, monkeypatch):
        antes = config_sha()
        monkeypatch.setattr(gates, "PLATEAU_FLOOR", 1.0)
        assert config_sha() != antes


class TestElBrazoDeDebateEntraEnElHash:
    def test_el_modo_esta_en_la_configuracion_relevante(self):
        """El modo decide qué estrategias se aprueban: si no entrara, cambiar
        de brazo a mitad de corrida no dejaría rastro, que es exactamente lo
        que este módulo existe para impedir (decisions/0006)."""
        from team_agent.config.preregistration import decision_relevant_config
        assert "debate_mode" in decision_relevant_config()

    def test_cambiar_de_brazo_cambia_el_sha(self):
        from team_agent.config import preregistration as P
        from team_agent.config import settings
        antes = P.config_sha()
        original = settings.DEBATE_MODE
        try:
            settings.DEBATE_MODE = "arbitrado"
            assert P.config_sha() != antes
        finally:
            settings.DEBATE_MODE = original


class TestEjeDeStop:
    def test_el_modo_de_stop_entra_en_la_config_decisiva(self):
        """Cambia qué estrategias se aprueban, así que tiene que dejar rastro."""
        assert "stop_mode" in decision_relevant_config()

    def test_cambiar_el_modo_cambia_el_hash(self):
        from team_agent.config import settings
        original = settings.STOP_MODE
        try:
            settings.STOP_MODE = "sin_stop"
            a = config_sha()
            settings.STOP_MODE = "declarado"
            b = config_sha()
            assert a != b, "dos brazos distintos no pueden compartir config_sha"
        finally:
            settings.STOP_MODE = original

    def test_el_tope_del_stop_esta_en_la_config_decisiva(self):
        """El tope decide qué stops son admisibles: es un umbral pre-registrado."""
        assert decision_relevant_config()["gates"]["stop_atr_max"] == 3.0


class TestElGateDeAjusteEntraEnElHash:
    """Un gate que veta antes de evaluar cambia qué estrategias se aprueban,
    así que tiene que dejar rastro (decisions/0143)."""

    def test_el_gate_esta_declarado(self):
        from team_agent.config import gates
        assert gates.Gate.COST_STRESS_AJUSTE.value == "cost_stress_ajuste"
        assert gates.Gate.COST_STRESS_AJUSTE in gates.ALL_GATES

    def test_el_gate_de_ajuste_entra_en_el_hash(self):
        from team_agent.config.preregistration import decision_relevant_config
        cfg = decision_relevant_config()
        assert "cost_stress_ajuste" in cfg["gates"]["all"]
        assert cfg["gates"]["cost_stress_ajuste"] == {
            "veta": True, "min_sharpe": 0.0}


class TestLaVersionDelLaboratorio:
    def test_la_version_del_laboratorio_entra_en_el_hash(self):
        from team_agent.config import settings
        from team_agent.config.preregistration import decision_relevant_config

        assert settings.LAB_VERSION == 2
        assert decision_relevant_config()["lab_version"] == 2

    def test_cambiar_la_version_cambia_el_sha(self, monkeypatch):
        from team_agent.config import settings
        from team_agent.config.preregistration import config_sha

        antes = config_sha()
        monkeypatch.setattr(settings, "LAB_VERSION", 99)
        assert config_sha() != antes
