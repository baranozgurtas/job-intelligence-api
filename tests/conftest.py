"""Shared test fixtures."""

import os
import sys

import pytest

# Ensure working directory is project root
os.chdir(os.path.join(os.path.dirname(__file__), ".."))
