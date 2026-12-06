#!/usr/bin/env python
"""See `python scripts/time_components.py --help`."""

from moe_adaptive_sampling.cli import latency_main

if __name__ == "__main__":  # required: vLLM starts worker processes with `spawn`
    latency_main()
