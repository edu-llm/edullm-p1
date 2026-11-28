# Every test under followups/ belongs to an OLMo-core tree rebuilt from the vendored
# base plus an overlay (see README.md) and only runs inside that rebuilt tree, so a
# root-level `pytest` must not collect them here.
collect_ignore_glob = ["*"]
