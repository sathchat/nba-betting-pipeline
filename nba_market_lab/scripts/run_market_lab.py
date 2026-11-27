"""Run from project root: python scripts/run_market_lab.py --help"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from market_lab.cli import main

if __name__ == '__main__':
    main()
