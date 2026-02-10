# src/ingestion/__main__.py
"""
Make ingestion module runnable as: python -m ingestion

This provides a convenient way to run the CLI without specifying the full path.
"""

from .cli import main

if __name__ == '__main__':
    main()
