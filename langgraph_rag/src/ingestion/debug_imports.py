#!/usr/bin/env python3
"""
Debug script - Find out exactly what's wrong with imports
"""

import sys
from pathlib import Path

current_file = Path(__file__).resolve()
print(f"Current file: {current_file}")

src_path = current_file.parent.parent
print(f"Calculated src path: {src_path}")
print(f"Does src path exist? {src_path.exists()}")

ingestion_path = src_path / "ingestion"
print(f"Ingestion path: {ingestion_path}")
print(f"Does ingestion path exist? {ingestion_path.exists()}")

init_file = ingestion_path / "__init__.py"
print(f"Init file: {init_file}")
print(f"Does __init__.py exist? {init_file.exists()}")

if init_file.exists():
    print(f"\n__init__.py size: {init_file.stat().st_size} bytes")
    print(f"First 200 chars of __init__.py:")
    print(init_file.read_text()[:200])

print(f"\nCurrent sys.path:")
for i, p in enumerate(sys.path[:5]):
    print(f"  {i}: {p}")

print(f"\nAdding {src_path} to sys.path...")
sys.path.insert(0, str(src_path))

print(f"\nNew sys.path[0]: {sys.path[0]}")

print(f"\nContents of {src_path}:")
for item in sorted(src_path.iterdir()):
    print(f"  - {item.name}")

print(f"\nContents of {ingestion_path}:")
for item in sorted(ingestion_path.iterdir()):
    print(f"  - {item.name}")

print(f"\n" + "="*60)
print("Attempting import...")
print("="*60)

try:
    import ingestion
    print(f"✅ SUCCESS! Imported ingestion: {ingestion}")
    print(f"   Location: {ingestion.__file__}")
except ImportError as e:
    print(f"❌ FAILED: {e}")
    
    # Try importing with full path manipulation
    print(f"\nTrying direct import of ingest_app...")
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "ingestion", 
            str(ingestion_path / "__init__.py")
        )
        if spec and spec.loader:
            ingestion = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(ingestion)
            print(f"✅ Direct import worked: {ingestion}")
        else:
            print(f"❌ Could not create spec")
    except Exception as e2:
        print(f"❌ Direct import also failed: {e2}")
        import traceback
        traceback.print_exc()