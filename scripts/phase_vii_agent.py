"""Enumerate all observable histories and alternative tool calls."""

from pathlib import Path
from policy_value_isomorph.lookup_agent import atlas
from run_phase_vi import save

if __name__ == "__main__":
    folder = Path(__file__).resolve().parents[1] / "experiments" / "phase_vii"
    rows = atlas()
    save(folder / "agent_atlas.json", rows)
    print(len(rows), "history-call entries")
