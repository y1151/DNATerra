"""Anchor simulator paths independently of the current working directory."""

from pathlib import Path


SOURCE_DIR = Path(__file__).resolve().parents[1]
