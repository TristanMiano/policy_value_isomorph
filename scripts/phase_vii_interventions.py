"""Score all fixed language prompts and tool worlds under changes of menu and temperature."""

import json
from policy_value_isomorph.sequence_sampling import agent_panel, language_panel
from run_phase_vii import OUT, save

if __name__ == "__main__":
    result = dict(
        language=language_panel(json.loads((OUT / "language.json").read_text())),
        color_words=language_panel(json.loads((OUT / "language_colors.json").read_text())),
        agent=agent_panel(),
    )
    save(OUT / "interventions.json", result)
