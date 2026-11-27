from maintidoc.agent import build_agent


def test_agent_passes_results_of_both_tools_to_answer():
    agent = build_agent(
        lambda question: [("text", question)],
        lambda question: [("image", question)],
        lambda groups: groups[0] + groups[1],
        lambda question, hits: (question, hits),
    )
    assert agent.invoke("Quel schéma ?") == (
        "Quel schéma ?",
        [("text", "Quel schéma ?"), ("image", "Quel schéma ?")],
    )
