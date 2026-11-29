#!/usr/bin/env python3
"""
Setup Cluster - One-time cluster initialization

Creates all necessary files and directories for multi-node operation.
"""

import os
from pathlib import Path

def setup():
    print("🔧 Setting up multi-node cluster...")
    
    # Create directories
    dirs = [
        'logs',
        'router',
        'config',
        'k8s'
    ]
    
    for d in dirs:
        Path(d).mkdir(exist_ok=True)
        print(f"  ✓ Created {d}/")
    
    # Create default upstreams file
    upstreams_path = Path('router/upstreams.json')
    if not upstreams_path.exists():
        upstreams_path.write_text('''{
  "upstreams": [],
  "auto_discover": true,
  "health_check_interval": 10
}''')
        print(f"  ✓ Created {upstreams_path}")
    
    # Create cluster config if missing
    config_path = Path('config/cluster.yaml')
    if not config_path.exists():
        print(f"  ✓ Cluster config will be created on first launch")
    
    # Make scripts executable
    scripts = [
        'scripts/run_multi_node.sh',
        'scripts/launch_cluster.py',
        'scripts/cluster_manager.py'
    ]
    
    for script in scripts:
        path = Path(script)
        if path.exists():
            os.chmod(path, 0o755)
            print(f"  ✓ Made executable: {script}")
    
    print()
    print("✅ Cluster setup complete!")
    print()
    print("Next steps:")
    print("  1. python scripts/launch_cluster.py --nodes 2")
    print("  2. python scripts/cluster_manager.py apply")
    print("  3. ./scripts/run_multi_node.sh")

if __name__ == '__main__':
    setup()
