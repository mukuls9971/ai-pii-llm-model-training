"""Thin compatibility wrapper around the package CLI."""

import fire

from pii_model.cli import CLI

if __name__ == "__main__":
    fire.Fire(CLI)
