"""Self-improving investigation agent: learn from code-scored runs (rejection-sampling SFT, then DPO).

The loop: run the agent -> score every report with the checker (the reward) -> keep passing reports
as SFT data and (pass, fail) pairs as preference data -> fine-tune a small model -> promote it only
if it beats the current model on held-out transactions without regressing any check.
"""
