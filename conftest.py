"""pytest configuration — adds project root to sys.path."""
import sys
from pathlib import Path

# Ensure the project root is on sys.path so `from src.xxx import` works
sys.path.insert(0, str(Path(__file__).parent))
