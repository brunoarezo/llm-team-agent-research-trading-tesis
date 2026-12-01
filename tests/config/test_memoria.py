"""Los modos de memoria, que son el eje del ablation (decisions/0078).

La curva de aprendizaje es plana en veintiuna sesiones y con la memoria siempre
encendida no se puede saber si eso se debe a la memoria o al diseño de la tarea.
Estos tests fijan qué ve el equipo en cada brazo.
"""

from __future__ import annotations

from datetime import date

import pytest

from team_agent.agents.researcher import build_prompt
from team_agent.config import memoria as M
from team_agent.schemas.memory import DesignRule, TeamMemory, VetoRecord
from team_agent.schemas.orchestrator import OrchestratorOutput


def _memoria_poblada() -> TeamMemory:
    m = TeamMemory(team_name="kimi")
    m.design_rules = [DesignRule(
        kind="sterile", pattern="LA-REGLA-APRENDIDA",
        scope={"symbol": "xauusd", "timeframe": "1h"}, n_support=3, session_added=1)]
    m.vetoed_strategies = [VetoRecord(
        id="X_xauusd_1h_deadbeef", strategy_name="EL-VETO-PREVIO",
        strategy_type="momentum", veto_reason="no supera el gate de costes",
        scope={"symbol": "xauusd", "timeframe": "1h"},
        veto_date=date(2026, 1, 1), session_number=1)]
    return m


def _prompt(modo):
    brief = OrchestratorOutput(mode="exploration", context_brief="-", focus_hint="-")
    return build_prompt(brief, _memoria_poblada(), "2022-01-01", n_ideas=3,
                        modo_memoria=modo)


class TestQueVeElEquipoEnCadaBrazo:
    def test_completa_ve_las_dos_mitades(self):
        p = _prompt("completa")
        assert "LA-REGLA-APRENDIDA" in p and "EL-VETO-PREVIO" in p

    def test_sin_memoria_no_ve_ninguna(self):
        """El brazo de control: cada sesión arranca de cero en lo aprendido."""
        p = _prompt("sin_memoria")
        assert "LA-REGLA-APRENDIDA" not in p
        assert "EL-VETO-PREVIO" not in p

    def test_solo_vetos_separa_las_dos_mitades(self):
        """32 de las 40 reglas son estériles: si el aporte estuviera en los
        vetos y no en las reglas, este brazo lo mostraría."""
        p = _prompt("solo_vetos")
        assert "EL-VETO-PREVIO" in p
        assert "LA-REGLA-APRENDIDA" not in p

    def test_el_resto_del_prompt_no_cambia_entre_brazos(self):
        """Si cambiara más que la memoria, el ablation mediría otra cosa."""
        completa, sin = _prompt("completa"), _prompt("sin_memoria")
        for trozo in ("exploration", "3"):
            assert trozo in completa and trozo in sin


class TestQuienAprende:
    def test_solo_los_brazos_con_memoria_escriben_reglas(self):
        assert M.aprende("completa")
        assert not M.aprende("sin_memoria")
        assert not M.aprende("solo_vetos"), (
            "si el brazo de solo-vetos siguiera escribiendo reglas, la memoria "
            "crecería sin que nadie las lea")


class TestLaTablaDeInterruptores:
    """Un brazo es exactamente esta fila: si un interruptor cambia sin que la
    tabla cambie, dos corridas se creen del mismo brazo y no lo son."""

    TABLA = {
        #                  vetos  reglas aprende terreno cobertura mejorador
        "completa":       (True,  True,  True,  False, False, False),
        "sin_memoria":    (False, False, False, False, False, False),
        "solo_vetos":     (True,  False, False, False, False, False),
        "v2":             (True,  True,  True,  True,  True,  True),
        "solo_terreno":   (False, False, False, True,  False, False),
    }

    @pytest.mark.parametrize("modo", sorted(TABLA))
    def test_cada_brazo_enciende_lo_que_dice(self, modo):
        assert (M.ve_vetos(modo), M.ve_reglas(modo), M.aprende(modo),
                M.ve_terreno(modo), M.desalojo_por_cobertura(modo),
                M.mejorador_ve_memoria(modo)) == self.TABLA[modo]

    def test_los_dos_modos_nuevos_son_ejecutables(self):
        assert "v2" in M.MODOS_EJECUTABLES and "solo_terreno" in M.MODOS_EJECUTABLES

    def test_el_defecto_no_cambia(self):
        """decisions/0118: cambiar el brazo por defecto en silencio ya rompió
        una comparación entera."""
        assert M.MODO_POR_DEFECTO == "completa"

    def test_solo_v2_descongela_la_memoria(self):
        """El desalojo por cobertura cambia QUÉ reglas sobreviven: si estuviera
        encendido en `completa`, la cola de sesiones v1 dejaría de ser cola."""
        for modo in ("completa", "sin_memoria", "solo_vetos", "solo_terreno"):
            assert not M.desalojo_por_cobertura(modo)


class TestElTerrenoEnElPrompt:
    def test_completa_produce_el_mismo_prompt_con_terreno_o_sin_el(self):
        """La condición de referencia no puede moverse ni un byte: las 233
        sesiones del control se comparan contra ella."""
        brief = OrchestratorOutput(mode="exploration", context_brief="-", focus_hint="-")
        sin = build_prompt(brief, _memoria_poblada(), "2022-01-01", n_ideas=3,
                           modo_memoria="completa")
        con = build_prompt(brief, _memoria_poblada(), "2022-01-01", n_ideas=3,
                           modo_memoria="completa", terreno="MAPA DEL TERRENO (...)")
        assert con == sin

    def test_v2_si_lo_inserta(self):
        brief = OrchestratorOutput(mode="exploration", context_brief="-", focus_hint="-")
        p = build_prompt(brief, _memoria_poblada(), "2022-01-01", n_ideas=3,
                         modo_memoria="v2", terreno="MAPA DEL TERRENO (...)")
        assert "MAPA DEL TERRENO" in p

    def test_solo_terreno_ve_el_mapa_y_nada_mas(self):
        """El brazo de ablación: aísla la señal dirigida de la normativa."""
        brief = OrchestratorOutput(mode="exploration", context_brief="-", focus_hint="-")
        p = build_prompt(brief, _memoria_poblada(), "2022-01-01", n_ideas=3,
                         modo_memoria="solo_terreno", terreno="MAPA DEL TERRENO (...)")
        assert "MAPA DEL TERRENO" in p
        assert "LA-REGLA-APRENDIDA" not in p and "EL-VETO-PREVIO" not in p


class TestH11ElPromptDeCompletaEsByteAByte:
    """Ruling H11: el sha256 del prompt de `completa` en el commit base
    (dc2e097, antes de la Tarea 5) con terreno=None y con terreno="algo" tiene
    que seguir siendo el mismo después del cambio: en `completa` el parámetro
    se ignora."""

    SHA_BASE = "a706faf9c19a5d4bdd0af2351c2c2cd71439011b069895ce6eb5acdde4cbb8d1"

    def _prompt(self, **kw):
        brief = OrchestratorOutput(mode="exploration", context_brief="-", focus_hint="-")
        return build_prompt(brief, _memoria_poblada(), "2022-01-01", n_ideas=3,
                            modo_memoria="completa", **kw)

    def test_sin_terreno(self):
        import hashlib
        assert hashlib.sha256(self._prompt().encode("utf-8")).hexdigest() == self.SHA_BASE

    def test_con_terreno_completa_lo_ignora(self):
        import hashlib
        p = self._prompt(terreno="MAPA DEL TERRENO (algún texto cualquiera)")
        assert hashlib.sha256(p.encode("utf-8")).hexdigest() == self.SHA_BASE


class TestValidacion:
    def test_un_modo_inventado_no_pasa(self):
        with pytest.raises(ValueError):
            M.validar("con_memoria_magica")

    def test_un_modo_declarado_pero_sin_implementar_no_se_puede_correr(self):
        """Dejarlo elegible daría corridas que se creen de un brazo y son de otro."""
        with pytest.raises(NotImplementedError):
            M.validar("curada_por_el_modelo")

    def test_los_ejecutables_pasan(self):
        for modo in M.MODOS_EJECUTABLES:
            assert M.validar(modo) == modo
