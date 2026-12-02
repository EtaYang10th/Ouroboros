"""Hermetic tests for SeedRegistrar (base_SOP pre-registration).

No LLM / no Qdrant: tools and skills load from disk; memory is exercised with a
fake vault that just records what was stored. Verifies the generic seed
mechanism: provenance tagging, native-vs-self-contained tool wiring,
header-aware chunking, skill seeding, and idempotency.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ouroboros.core.md_chunker import chunk_markdown
from ouroboros.core.schemas import Provenance
from ouroboros.evolution.seed_registrar import SeedRegistrar
from ouroboros.evolution.skill_packer import SkillPacker
from ouroboros.evolution.tool_registry import ToolRegistry, ToolSource


# --------------------------------------------------------------------------
# Helpers / fixtures
# --------------------------------------------------------------------------
class FakeMemoryVault:
    """Records stored memories without embeddings/Qdrant."""

    def __init__(self):
        self.stored = []
        self.deleted = []

    async def store(self, memory):
        self.stored.append(memory)
        return memory.id

    async def delete(self, memory_id):
        self.deleted.append(memory_id)
        # Reflect deletion in the stored list so tests can assert net state.
        before = len(self.stored)
        self.stored = [m for m in self.stored if m.id != memory_id]
        return len(self.stored) < before


def _make_base_dir(tmp_path: Path) -> Path:
    """Build a minimal base_SOP/ tree under tmp."""
    base = tmp_path / "base_SOP"
    (base / "tools").mkdir(parents=True)
    (base / "skills" / "demo_skill").mkdir(parents=True)
    (base / "memory" / "policies").mkdir(parents=True)

    # A native tool spec (no run()).
    (base / "tools" / "native_tool.py").write_text(
        '__TOOL_META__ = {\n'
        '    "name": "native_tool",\n'
        '    "description": "a native builtin",\n'
        '    "source": "builtin",\n'
        '    "provenance": "base",\n'
        '    "native": True,\n'
        '    "input_schema": {"x": "str"},\n'
        '    "tags": ["base", "builtin"],\n'
        '}\n'
    )
    # A self-contained tool spec (with run()).
    (base / "tools" / "echo_tool.py").write_text(
        '__TOOL_META__ = {\n'
        '    "name": "echo_tool",\n'
        '    "description": "echoes input",\n'
        '    "source": "user",\n'
        '    "provenance": "base",\n'
        '    "native": False,\n'
        '    "input_schema": {"text": "str"},\n'
        '    "tags": ["base"],\n'
        '}\n'
        'def run(text: str = "") -> str:\n'
        '    return f"echo: {text}"\n'
    )

    # A seed skill.
    (base / "skills" / "demo_skill" / "meta.json").write_text(
        json.dumps({
            "name": "demo_skill",
            "tools": ["echo_tool", "native_tool"],
            "description": "demo seed skill",
            "id": "seed01",
        })
    )
    (base / "skills" / "demo_skill" / "instructions.md").write_text(
        "# Demo\nUse echo then native."
    )

    # A long policy doc for chunking.
    doc = ["# Big Policy", ""]
    doc.append("## Section A")
    doc.append("Alpha paragraph. " * 80)
    doc.append("")
    doc.append("## Section B")
    doc.append("Beta paragraph. " * 80)
    (base / "memory" / "policies" / "big_policy.md").write_text("\n".join(doc))

    # No chunker file is planted here: chunking is a core capability
    # (ouroboros.core.md_chunker), so a seed memory dir only has to hold
    # DOCUMENTS. It used to be loaded by path out of this directory, which meant
    # a synthetic base dir had to copy one patch's file in to work at all.

    # A short principles json.
    (base / "memory" / "principles.json").write_text(
        json.dumps([
            {"type": "strategic", "content": "Prefer checking availability first."},
            {"type": "tool", "content": "echo_tool returns its input prefixed."},
        ])
    )
    return base


@pytest.fixture(autouse=True)
def _isolate_suppression_scope():
    """Cross-registrar suppression is process-global; keep tests independent."""
    SeedRegistrar.reset_suppression_scope()
    yield
    SeedRegistrar.reset_suppression_scope()


def _make_registrar(tmp_path, base, with_mem=True):
    reg = ToolRegistry(data_dir=str(tmp_path / "rt" / "tools"))
    sp = SkillPacker(data_dir=str(tmp_path / "rt" / "skills"))
    mv = FakeMemoryVault() if with_mem else None
    sr = SeedRegistrar(
        tool_registry=reg,
        skill_packer=sp,
        memory_vault=mv,
        base_dir=str(base),
        state_dir=str(tmp_path / "rt" / ".sea"),
    )
    return sr, reg, sp, mv


# --------------------------------------------------------------------------
# Tests
# --------------------------------------------------------------------------
async def test_register_all_loads_tools_skills_memory(tmp_path):
    base = _make_base_dir(tmp_path)
    sr, reg, sp, mv = _make_registrar(tmp_path, base)

    report = await sr.register_all()

    # Tools
    assert report["tools"]["registered"] == 2
    native = reg.get("native_tool")
    echo = reg.get("echo_tool")
    assert native is not None and echo is not None
    assert native.provenance == "base" and echo.provenance == "base"
    assert native.source == ToolSource.BUILTIN
    assert echo.source == ToolSource.USER
    # native => engine-dispatched (no code_path); self-contained => spec file path
    assert native.code_path is None
    assert echo.code_path is not None and echo.code_path.endswith("echo_tool.py")

    # Skills
    assert report["skills"]["registered"] == 1
    skill = sp.get_skill("demo_skill")
    assert skill is not None
    assert skill.provenance == "base"
    assert set(skill.tools) == {"echo_tool", "native_tool"}

    # Memory: 2 short principles + chunks from the long doc
    assert mv is not None
    assert report["memory"]["chunks"] >= 4  # 2 principles + >=2 doc chunks
    assert all(m.provenance == Provenance.BASE for m in mv.stored)


async def test_idempotent_marker(tmp_path):
    base = _make_base_dir(tmp_path)
    sr, reg, sp, mv = _make_registrar(tmp_path, base)

    await sr.register_all()
    first_mem = len(mv.stored)
    assert first_mem > 0

    # Second call must be a no-op (marker present): no duplicate stores.
    report2 = await sr.register_all()
    assert report2.get("skipped") == "already_registered"
    assert len(mv.stored) == first_mem

    # force=True reloads.
    report3 = await sr.register_all(force=True)
    assert "tools" in report3
    assert len(mv.stored) == first_mem * 2


def test_chunk_markdown_keeps_header_context_and_size(tmp_path):
    """The core chunker: header breadcrumbs survive, sizes stay bounded."""
    base = _make_base_dir(tmp_path)
    text = (base / "memory" / "policies" / "big_policy.md").read_text()
    chunks = chunk_markdown(text)

    assert len(chunks) >= 2
    # No chunk should be dramatically over target (1800 + header prefix margin).
    assert all(len(c) <= 2100 for c in chunks)
    # Header context is prepended (the doc title shows up in chunks).
    assert any("Big Policy" in c for c in chunks)
    assert any("Section A" in c for c in chunks)
    assert any("Section B" in c for c in chunks)


async def test_seed_memory_is_chunked_without_any_chunker_file_in_the_dir(tmp_path):
    """A seed memory dir holds DOCUMENTS; the chunker is the core's own.

    The chunker used to be imported by path from the seed dir, so only the ONE
    patch that happened to ship ``chunk_policies.py`` got its memory chunked;
    every other patch's ``base_SOP/memory/`` silently registered nothing, by
    accident of a missing file rather than by design.
    """
    base = tmp_path / "base_no_chunker"
    (base / "memory" / "policies").mkdir(parents=True)
    doc = ["# Doc", ""] + ["Body paragraph. " * 40, ""] * 6
    (base / "memory" / "policies" / "ref.md").write_text("\n".join(doc))
    assert not (base / "memory" / "chunk_policies.py").exists()

    sr, _, _, mv = _make_registrar(tmp_path, base)
    report = await sr.register_all()

    assert report["memory"]["files"] == 1
    assert report["memory"]["chunks"] >= 2
    assert len(mv.stored) == report["memory"]["chunks"]
    assert all(m.provenance is Provenance.BASE for m in mv.stored)


def test_oversized_table_row_is_split(tmp_path):
    """Test that giant table rows with <br> tags get properly split."""
    # A giant single row with <br> tags (mimics reference tables).
    giant_row = "| Scenarios | All | " + "<br>".join(f"Claim {i}: " + "x" * 80 for i in range(30)) + " |"
    text = f"# T\n\n## Tbl\n{giant_row}\n"
    chunks = chunk_markdown(text)
    # No chunk should be dramatically over budget despite the unbroken block.
    assert max(len(c) for c in chunks) <= 2100


async def test_missing_base_dir_is_safe(tmp_path):
    sr = SeedRegistrar(
        tool_registry=ToolRegistry(data_dir=str(tmp_path / "rt" / "tools")),
        base_dir=str(tmp_path / "does_not_exist"),
        state_dir=str(tmp_path / "rt" / ".sea"),
    )
    report = await sr.register_all()
    assert report.get("skipped") == "no_base_dir"


async def test_tolerant_skill_loading_bare_md_and_no_meta(tmp_path):
    """Non-standard seed skills register too: a bare .md file and a dir with
    only instructions.md (no meta.json). Read full text, name from path."""
    base = tmp_path / "base_SOP"
    skills = base / "skills"
    skills.mkdir(parents=True)

    # 1. A bare top-level .md file (no directory, no meta.json).
    (skills / "quick_tip.md").write_text("Always check ffprobe before extracting.\nThen proceed.")

    # 2. A directory with instructions.md but NO meta.json.
    nometa = skills / "nometa_skill"
    nometa.mkdir()
    (nometa / "instructions.md").write_text("Transcribe audio first.\nThen OCR frames.")

    # 3. A directory with an arbitrarily-named .md and no meta.json.
    arbitrary = skills / "arbitrary_skill"
    arbitrary.mkdir()
    (arbitrary / "notes.md").write_text("Use web_search then web_fetch for sourcing.")

    reg = ToolRegistry(data_dir=str(tmp_path / "rt" / "tools"))
    sp = SkillPacker(data_dir=str(tmp_path / "rt" / "skills"))
    sr = SeedRegistrar(
        tool_registry=reg, skill_packer=sp, base_dir=str(base),
        state_dir=str(tmp_path / "rt" / ".sea"),
    )

    report = await sr.register_all()
    assert report["skills"]["registered"] == 3
    names = set(report["skills"]["names"])
    assert names == {"quick_tip", "nometa_skill", "arbitrary_skill"}

    bare = sp.get_skill("quick_tip")
    assert bare is not None
    assert bare.provenance == "base"
    assert bare.tools == []
    # abstract falls back to the first instructions line.
    assert bare.abstract == "Always check ffprobe before extracting."
    assert "Then proceed." in bare.instructions

    nm = sp.get_skill("nometa_skill")
    assert nm is not None and nm.abstract == "Transcribe audio first."

    arb = sp.get_skill("arbitrary_skill")
    assert arb is not None and "web_search" in arb.instructions


async def test_tolerant_skill_loading_skips_empty(tmp_path):
    """An empty dir / empty .md registers nothing (no crash, quiet skip)."""
    base = tmp_path / "base_SOP"
    skills = base / "skills"
    skills.mkdir(parents=True)
    (skills / "empty_dir").mkdir()           # no files at all
    (skills / "blank.md").write_text("   \n")  # whitespace only

    reg = ToolRegistry(data_dir=str(tmp_path / "rt" / "tools"))
    sp = SkillPacker(data_dir=str(tmp_path / "rt" / "skills"))
    sr = SeedRegistrar(
        tool_registry=reg, skill_packer=sp, base_dir=str(base),
        state_dir=str(tmp_path / "rt" / ".sea"),
    )
    report = await sr.register_all()
    assert report["skills"]["registered"] == 0


async def test_skill_md_scan_is_non_recursive(tmp_path):
    """The .md lookup must NOT reach into nested subfolders — scope is confined
    to base_SOP/skills/ (top level) and each skill's own direct children."""
    base = tmp_path / "base_SOP"
    skills = base / "skills"
    skills.mkdir(parents=True)

    # A skill dir whose ONLY .md lives in a nested subfolder (should be ignored,
    # the dir has nothing usable at its own level -> skipped).
    nested = skills / "nested_skill"
    (nested / "deep").mkdir(parents=True)
    (nested / "deep" / "buried.md").write_text("This must not be picked up.")

    reg = ToolRegistry(data_dir=str(tmp_path / "rt" / "tools"))
    sp = SkillPacker(data_dir=str(tmp_path / "rt" / "skills"))
    sr = SeedRegistrar(
        tool_registry=reg, skill_packer=sp, base_dir=str(base),
        state_dir=str(tmp_path / "rt" / ".sea"),
    )
    report = await sr.register_all()
    # Nested-only markdown is not surfaced -> nothing registered.
    assert report["skills"]["registered"] == 0
    assert sp.get_skill("nested_skill") is None


# --------------------------------------------------------------------------
# Suppression manifest (base_SOP/suppressed.json)
# --------------------------------------------------------------------------
async def test_suppression_skips_registration(tmp_path):
    """A name in suppressed.json is NOT registered on a fresh load."""
    base = _make_base_dir(tmp_path)
    # Suppress the self-contained tool and the demo skill.
    (base / "suppressed.json").write_text(json.dumps({
        "tools": ["echo_tool"],
        "skills": ["demo_skill"],
        "memory": [],
    }))
    sr, reg, sp, mv = _make_registrar(tmp_path, base)

    report = await sr.register_all()

    # echo_tool suppressed; native_tool still registered.
    assert reg.get("echo_tool") is None
    assert reg.get("native_tool") is not None
    assert report["tools"]["registered"] == 1
    # demo_skill suppressed.
    assert sp.get_skill("demo_skill") is None
    assert report["skills"]["registered"] == 0


async def test_suppression_cannot_block_builtins(tmp_path):
    """Builtin native tool names listed in the manifest are ignored (kept)."""
    base = _make_base_dir(tmp_path)
    # Use names from _UNSUPPRESSIBLE_TOOLS (structural engine capabilities that
    # cannot be suppressed). NOTE: web_search is a builtin but intentionally
    # NOT unsuppressible — it is a capability an operator may want to disable.
    (base / "suppressed.json").write_text(json.dumps({
        "tools": ["python_executor", "web_fetch"],
        "skills": [],
        "memory": [],
    }))
    sr, reg, sp, mv = _make_registrar(tmp_path, base)
    reg.register_builtins()  # python_executor/web_fetch/... present

    await sr.register_all()

    # Structural builtins survive — they cannot be suppressed.
    assert reg.get("python_executor") is not None
    assert reg.get("web_fetch") is not None


async def test_suppression_removes_from_warm_pool(tmp_path):
    """A name suppressed AFTER assets were registered is removed on next startup
    even though the marker short-circuits re-registration."""
    base = _make_base_dir(tmp_path)
    sr, reg, sp, mv = _make_registrar(tmp_path, base)

    # First run: no suppression, everything registers + marker written.
    await sr.register_all()
    assert reg.get("echo_tool") is not None
    assert sp.get_skill("demo_skill") is not None

    # Now add a suppression manifest and re-run with the SAME warm pools.
    (base / "suppressed.json").write_text(json.dumps({
        "tools": ["echo_tool"],
        "skills": ["demo_skill"],
        "memory": [],
    }))
    sr2 = SeedRegistrar(
        tool_registry=reg, skill_packer=sp, memory_vault=mv,
        base_dir=str(base), state_dir=str(tmp_path / "rt" / ".sea"),
    )
    report = await sr2.register_all()

    # Marker present => registration skipped, but suppression still enforced.
    assert report.get("skipped") == "already_registered"
    assert reg.get("echo_tool") is None
    assert sp.get_skill("demo_skill") is None
    assert "echo_tool" in report["suppressed"]["tools"]
    assert "demo_skill" in report["suppressed"]["skills"]


async def test_suppression_does_not_touch_evolved_same_name(tmp_path):
    """Suppression is scoped to BASE assets; an evolved tool sharing the name
    is left alone (governed by the Judge lifecycle, not this manifest)."""
    from ouroboros.evolution.tool_registry import ToolEntry

    base = _make_base_dir(tmp_path)
    (base / "suppressed.json").write_text(json.dumps({
        "tools": ["echo_tool"], "skills": [], "memory": [],
    }))
    sr, reg, sp, mv = _make_registrar(tmp_path, base)
    # Register an EVOLVED tool with the same name as the suppressed base tool.
    reg.register(ToolEntry(
        id="evolved_echo", name="echo_tool", description="evolved variant",
        source=ToolSource.SYNTHESIZED, provenance="evolved",
    ))

    await sr.register_all()

    # The evolved echo_tool must survive (not our asset to suppress).
    surviving = reg.get("echo_tool")
    assert surviving is not None
    assert surviving.provenance == "evolved"


# --------------------------------------------------------------------------
# Code-path self-healing (stale warm-pool paths after a spec file moves)
# --------------------------------------------------------------------------
async def test_heal_stale_code_path_on_marker_short_circuit(tmp_path):
    """A seed tool whose spec file MOVED keeps a dead code_path in the warm
    pool; the marker skips re-registration. register_all must heal the path
    back to the spec that exists in THIS base_dir, without --reset."""
    base = _make_base_dir(tmp_path)
    sr, reg, sp, mv = _make_registrar(tmp_path, base)

    # First run: echo_tool registers with a valid code_path + marker written.
    await sr.register_all()
    echo = reg.get("echo_tool")
    assert echo is not None and Path(echo.code_path).exists()

    # Simulate the migration bug: point the warm-pool entry at a now-missing
    # path (as if the spec had lived elsewhere and moved into THIS base_dir).
    echo.code_path = str(tmp_path / "gone" / "echo_tool.py")
    reg.register(echo)
    assert not Path(reg.get("echo_tool").code_path).exists()

    # Re-run with the same warm pool: marker present => registration skipped,
    # but the stale code_path must be healed back to the real spec file.
    sr2 = SeedRegistrar(
        tool_registry=reg, skill_packer=sp, memory_vault=mv,
        base_dir=str(base), state_dir=str(tmp_path / "rt" / ".sea"),
    )
    report = await sr2.register_all()
    assert report.get("skipped") == "already_registered"
    assert "echo_tool" in report.get("healed_code_paths", [])
    healed = reg.get("echo_tool")
    assert Path(healed.code_path).exists()
    assert healed.code_path.endswith("echo_tool.py")


async def test_heal_ignores_valid_and_evolved_paths(tmp_path):
    """Healing only touches base tools with a MISSING path: a valid base path
    is left as-is, and an evolved tool sharing the name is never re-pointed."""
    from ouroboros.evolution.tool_registry import ToolEntry

    base = _make_base_dir(tmp_path)
    sr, reg, sp, mv = _make_registrar(tmp_path, base)
    await sr.register_all()

    # A valid base path is untouched (not in the healed list).
    healed = sr._heal_tool_code_paths()
    assert "echo_tool" not in healed

    # An evolved tool with a missing path is NOT ours to heal.
    reg.register(ToolEntry(
        id="evolved_echo2", name="echo_tool", description="evolved",
        source=ToolSource.SYNTHESIZED, provenance="evolved",
        code_path=str(tmp_path / "nope" / "x.py"),
    ))
    healed2 = sr._heal_tool_code_paths()
    assert "echo_tool" not in healed2
    # The evolved entry is left with its (missing) path untouched.
    assert reg.get("echo_tool").provenance == "evolved"


async def test_suppression_removes_memory_chunks(tmp_path):
    """Suppressing a policy doc name removes its warm-pool chunks by id."""
    base = _make_base_dir(tmp_path)
    sr, reg, sp, mv = _make_registrar(tmp_path, base)
    # First load registers big_policy chunks.
    await sr.register_all()
    big_chunks = [m for m in mv.stored if "Big Policy" in m.content]
    assert len(big_chunks) >= 2

    # Suppress the big_policy doc and re-run on the warm vault.
    (base / "suppressed.json").write_text(json.dumps({
        "tools": [], "skills": [], "memory": ["big_policy"],
    }))
    sr2 = SeedRegistrar(
        tool_registry=reg, skill_packer=sp, memory_vault=mv,
        base_dir=str(base), state_dir=str(tmp_path / "rt" / ".sea"),
    )
    report = await sr2.register_all()
    assert report["suppressed"]["memory"] >= 2
    # Big Policy chunks deleted; principles remain.
    assert not any("Big Policy" in m.content for m in mv.stored)


# --------------------------------------------------------------------------
# Restoring a seed tool that VANISHED from the warm pool
#
# This is the lifelong run_bash regression: the entry was gone (not stale, not
# dead — absent), the marker suppressed re-registration, and every agent call
# came back "Unknown tool 'run_bash'" for 201 runs.
# --------------------------------------------------------------------------
async def test_missing_seed_tool_is_restored_on_marker_short_circuit(tmp_path):
    base = _make_base_dir(tmp_path)
    sr, reg, sp, mv = _make_registrar(tmp_path, base)

    await sr.register_all()
    assert reg.get("echo_tool") is not None

    # Simulate the loss: the entry vanished from disk without a tombstone.
    import json as _json
    path = reg._registry_path
    data = _json.loads(path.read_text())
    data["tools"] = [t for t in data["tools"] if t["name"] != "echo_tool"]
    path.write_text(_json.dumps(data))
    reg.refresh_from_disk()
    assert reg.get("echo_tool") is None

    sr2 = SeedRegistrar(
        tool_registry=reg, skill_packer=sp, memory_vault=mv,
        base_dir=str(base), state_dir=str(tmp_path / "rt" / ".sea"),
    )
    report = await sr2.register_all()

    assert report.get("skipped") == "already_registered"
    assert "echo_tool" in report.get("restored_missing_tools", [])
    restored = reg.get("echo_tool")
    assert restored is not None, "vanished seed tool was not restored"
    assert restored.provenance == "base"
    assert Path(restored.code_path).exists()


async def test_restore_does_not_resurrect_suppressed_tools(tmp_path):
    """A suppressed tool is absent ON PURPOSE and must stay absent."""
    base = _make_base_dir(tmp_path)
    sr, reg, sp, mv = _make_registrar(tmp_path, base)
    await sr.register_all()

    (base / "suppressed.json").write_text(json.dumps({
        "tools": ["echo_tool"], "skills": [], "memory": [],
    }))
    sr2 = SeedRegistrar(
        tool_registry=reg, skill_packer=sp, memory_vault=mv,
        base_dir=str(base), state_dir=str(tmp_path / "rt" / ".sea"),
    )
    report = await sr2.register_all()

    assert "echo_tool" not in report.get("restored_missing_tools", [])
    assert reg.get("echo_tool") is None


async def test_restore_is_a_noop_when_nothing_is_missing(tmp_path):
    base = _make_base_dir(tmp_path)
    sr, reg, sp, mv = _make_registrar(tmp_path, base)
    await sr.register_all()

    sr2 = SeedRegistrar(
        tool_registry=reg, skill_packer=sp, memory_vault=mv,
        base_dir=str(base), state_dir=str(tmp_path / "rt" / ".sea"),
    )
    report = await sr2.register_all()
    assert report.get("restored_missing_tools") == []


async def test_expected_tool_names_excludes_suppressed(tmp_path):
    """The preflight contract source: declared tools minus suppressed ones."""
    base = _make_base_dir(tmp_path)
    sr, reg, sp, mv = _make_registrar(tmp_path, base)
    assert sr.expected_tool_names() == {"native_tool", "echo_tool"}

    (base / "suppressed.json").write_text(json.dumps({
        "tools": ["echo_tool"], "skills": [], "memory": [],
    }))
    sr2 = SeedRegistrar(
        tool_registry=reg, skill_packer=sp, memory_vault=mv,
        base_dir=str(base), state_dir=str(tmp_path / "rt" / ".sea"),
    )
    assert sr2.expected_tool_names() == {"native_tool"}


async def test_a_tool_suppressed_by_a_sibling_registrar_is_not_restored(tmp_path):
    """Core must not resurrect what the ACTIVE PATCH suppressed.

    Suppression is global once enforced, but each registrar reads only its own
    manifest. Without cross-registrar awareness the core kept restoring the
    patch-suppressed tool, and the presence preflight then demanded it -- which
    aborted a real run.
    """
    core_base = _make_base_dir(tmp_path)  # ships echo_tool, suppresses nothing
    patch_base = tmp_path / "patch_SOP"
    (patch_base / "tools").mkdir(parents=True)
    (patch_base / "suppressed.json").write_text(json.dumps({
        "tools": ["echo_tool"], "skills": [], "memory": [],
    }))

    reg = ToolRegistry(data_dir=str(tmp_path / "rt" / "tools"))
    sp = SkillPacker(data_dir=str(tmp_path / "rt" / "skills"))
    state = str(tmp_path / "rt" / ".sea")

    core = SeedRegistrar(tool_registry=reg, skill_packer=sp,
                         memory_vault=FakeMemoryVault(), base_dir=str(core_base),
                         state_dir=state)
    await core.register_all()
    assert reg.get("echo_tool") is not None

    # The patch registrar loads its manifest and removes the tool.
    patch_sr = SeedRegistrar(tool_registry=reg, skill_packer=sp,
                             base_dir=str(patch_base), state_dir=state)
    await patch_sr.register_all()
    assert reg.get("echo_tool") is None, "patch suppression did not take effect"

    # A later core startup must LEAVE IT ALONE.
    core2 = SeedRegistrar(tool_registry=reg, skill_packer=sp,
                          memory_vault=FakeMemoryVault(), base_dir=str(core_base),
                          state_dir=state)
    report = await core2.register_all()
    assert "echo_tool" not in report.get("restored_missing_tools", [])
    assert reg.get("echo_tool") is None
    # ...and must not demand it in the presence contract either.
    assert "echo_tool" not in core2.expected_tool_names()


def test_preflight_seed_tool_presence_is_fatal_when_a_tool_is_missing(tmp_path):
    """run_eval must refuse to start rather than burn hundreds of tasks."""
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    from run_eval import _preflight_seed_tool_presence

    reg = ToolRegistry(data_dir=str(tmp_path / "rt" / "tools"))

    class _Registrar:
        def expected_tool_names(self):
            return {"run_bash", "run_sql"}

    with pytest.raises(RuntimeError, match="run_bash"):
        _preflight_seed_tool_presence(reg, [_Registrar()], set())


def test_preflight_ignores_suppressed_tools(tmp_path):
    """A suppressed tool is absent on purpose and must not abort the run.

    This is the exact regression that killed a real batch, reproduced with the
    live configuration that still has this shape: the core base_SOP declares
    web_search, a domain patch suppresses it (it prefers its own search tool), and
    the preflight demanded it anyway because each registrar only sees its own
    manifest.
    """
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    from run_eval import _preflight_seed_tool_presence

    reg = ToolRegistry(data_dir=str(tmp_path / "rt" / "tools"))

    class _CoreRegistrar:
        _suppressed = {"tools": set(), "skills": set(), "memory": set()}

        def expected_tool_names(self):
            return {"web_search"}

    class _PatchRegistrar:
        _suppressed = {"tools": {"web_search"}, "skills": set(), "memory": set()}

        def expected_tool_names(self):
            return set()

    _preflight_seed_tool_presence(reg, [_CoreRegistrar(), _PatchRegistrar()], set())


def test_preflight_seed_tool_presence_checks_loader_declared_tools(tmp_path):
    """A tool named only by the dataloader's PROMPT is checked too."""
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    from run_eval import _preflight_seed_tool_presence

    reg = ToolRegistry(data_dir=str(tmp_path / "rt" / "tools"))
    with pytest.raises(RuntimeError, match="run_bash"):
        _preflight_seed_tool_presence(reg, [], {"run_bash"})


def test_preflight_seed_tool_presence_passes_when_all_present(tmp_path):
    import sys

    from ouroboros.evolution.tool_registry import ToolEntry

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    from run_eval import _preflight_seed_tool_presence

    reg = ToolRegistry(data_dir=str(tmp_path / "rt" / "tools"))
    for name in ("run_bash", "run_sql"):
        reg.register(ToolEntry(
            id=f"seed_{name}", name=name, description=name,
            source=ToolSource.USER, provenance="base",
        ))

    class _Registrar:
        def expected_tool_names(self):
            return {"run_bash", "run_sql"}

    _preflight_seed_tool_presence(reg, [_Registrar()], {"run_bash"})


def test_contract_tools_are_a_floor_curation_cannot_remove():
    """Asset curation may narrow the tool set but not erase the graded path.

    Curation returning [] is a legitimate 'no tool needed' ruling and is usually
    harmless. But when the dataset's contract says an answer is only credible if it
    was executed in the task's own environment, dropping that tool leaves the
    subtask unable to produce any evidence. Measured on a 100-task lifelong run: 13
    of 264 subtasks were handed an empty tool set, and os_interaction:370 — where
    BOTH subtasks were empty — executed nothing and submitted an empty answer.
    """
    from ouroboros.core.delivery import DeliveryContract
    from ouroboros.core.schemas import Task

    task = Task(query="do it", context={"delivery_contract": {
        "fence_language": "bash", "sandbox_tools": ["run_bash"],
    }})
    contract = DeliveryContract.from_context(task.context)
    required = list(contract.sandbox_tools)

    # This mirrors the floor logic in Worker._run_one_subtask.
    def apply_floor(curated):
        if not required or curated is None:
            return curated
        return list(curated) + [t for t in required if t not in curated]

    assert apply_floor([]) == ["run_bash"], "empty curation must regain the floor"
    assert apply_floor(["file_read"]) == ["file_read", "run_bash"]
    # Already present -> untouched, no duplicate.
    assert apply_floor(["run_bash", "file_read"]) == ["run_bash", "file_read"]
    # None means "ALL tools" and must stay that way.
    assert apply_floor(None) is None


def test_no_contract_leaves_curation_untouched():
    """A dataset that declares no contract keeps curation fully in charge."""
    from ouroboros.core.delivery import DeliveryContract
    from ouroboros.core.schemas import Task

    task = Task(query="q", context={"item_id": "x"})
    assert DeliveryContract.from_context(task.context) is None


def test_lifelong_loader_declares_the_tools_its_prompts_name():
    """Guard the loader/prompt contract: if a prompt names it, declare it."""
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from patch.lifelong_patch.dataloader.lifelong_loader import LifelongAgentBenchLoader

    declared = set(LifelongAgentBenchLoader.required_tools)
    assert {"run_bash", "run_sql"} <= declared


async def test_deliberately_removed_seed_tool_is_not_restored(tmp_path):
    base = _make_base_dir(tmp_path)
    sr, reg, sp, mv = _make_registrar(tmp_path, base)
    await sr.register_all()
    reg.unregister("echo_tool", reason="operator removed it")

    sr2 = SeedRegistrar(
        tool_registry=reg, skill_packer=sp, memory_vault=mv,
        base_dir=str(base), state_dir=str(tmp_path / "rt" / ".sea"),
    )
    report = await sr2.register_all()
    assert "echo_tool" not in report.get("restored_missing_tools", [])
    assert reg.get("echo_tool") is None
