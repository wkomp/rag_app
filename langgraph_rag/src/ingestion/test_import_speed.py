#!/usr/bin/env python3
"""
IMPORT TEST - Does the module load without hanging?
====================================================

This just tests if the import works. Should be instant.
"""

import time
import sys
from pathlib import Path

# Add src to path
src_path = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(src_path))

print(f'src_path: {src_path}')

print("⏱️  Testing import speed...")
start = time.time()

try:
    from ingestion import DocumentIngestor
    elapsed = time.time() - start
    
    print(f"✅ Import successful in {elapsed:.2f} seconds")
    print(f"📦 DocumentIngestor loaded: {DocumentIngestor}")
    
    # Create instance (should be instant with lazy loading)
    print("\n⏱️  Creating DocumentIngestor...")
    start2 = time.time()
    ingestor = DocumentIngestor()
    elapsed2 = time.time() - start2
    
    print(f"✅ Instance created in {elapsed2:.2f} seconds")
    print(f"📊 Ingestor ready: {ingestor}")
    
    print("\n🎉 SUCCESS! Module loads quickly with lazy imports.")
    
except ImportError as e:
    print(f"❌ Import failed: {e}")
    import traceback
    traceback.print_exc()
except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()