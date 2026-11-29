"""Evaluation-only market math: odds conversion and de-vigging, edge reports, odds payloads."""

# `modeling.evaluation` and `market.market` import each other (evaluation resolves its forward
# references to `MarketEdgeReport` / `LineBettingReport` at the bottom of its module). Loading
# evaluation first makes either import order work, as the old flat `core/__init__` ordering did.
import sports_ml.core.modeling.evaluation  # noqa: F401
