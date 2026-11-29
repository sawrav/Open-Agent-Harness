#!/usr/bin/env python3
"""
Launch Cluster - Zero-config multi-node setup

Single entry point that detects environment and launches appropriate cluster
configuration with sensible defaults.
"""

import os
import sys
import argparse
from pathlib import Path

def detect_environment():
    """Detect if running in Docker, Kubernetes, or local"""
    if os.path.exists('/.dockerenv'):
        return 'docker'
    if os.path.exists('/var/run/secrets/kubernetes.io'):
        return 'kubernetes'
    return 'local'

def launch_local(nodes=2, model=None):
    """Launch local multi-node cluster"""
    model = model or os.environ.get('VLLM_MODEL', 'meta-models/Muse-Glimmer-30B')
    
    print(f"🖥️  Local cluster: {nodes} nodes, model={model}")
    
    # Use orchestrator for local
    sys.argv = ['orchestrator', '--nodes', str(nodes), '--model', model, '--all']
    from scripts.multi_node_orchestrator import main
    main()

def launch_docker(nodes=2, model=None):
    """Launch Docker Compose cluster"""
    import subprocess
    model = model or os.environ.get('VLLM_MODEL', 'meta-models/Muse-Glimmer-30B')
    
    print(f"🐳 Docker cluster: {nodes} nodes, model={model}")
    print("Using docker-compose.multi.yml...")
    
    # Set env for compose
    env = os.environ.copy()
    env['VLLM_MODEL'] = model
    
    subprocess.run(
        ['docker', 'compose', '-f', 'docker-compose.multi.yml', 'up', '--build'],
        env=env
    )

def launch_kubernetes(nodes=2, model=None):
    """Launch Kubernetes cluster"""
    import subprocess
    model = model or os.environ.get('VLLM_MODEL', 'meta-models/Muse-Glimmer-30B')
    
    print(f"☸️  Kubernetes cluster: {nodes} nodes, model={model}")
    
    # Apply manifests with model substitution
    print("Applying Kubernetes manifests...")
    subprocess.run(['kubectl', 'apply', '-f', 'k8s/'])
    
    # Scale deployment
    subprocess.run(['kubectl', 'scale', 'deployment', 'vllm-node', f'--replicas={nodes}'])

def main():
    parser = argparse.ArgumentParser(description='Launch multi-agent cluster')
    parser.add_argument('--nodes', '-n', type=int, default=2)
    parser.add_argument('--model', '-m', default=None)
    parser.add_argument('--env', choices=['auto', 'local', 'docker', 'k8s'], default='auto')
    parser.add_argument('--nodes-config', help='JSON config for nodes')
    
    args = parser.parse_args()
    
    env = args.env
    if env == 'auto':
        env = detect_environment()
    
    print(f"🚀 Launching {env} cluster...")
    print(f"   Nodes: {args.nodes}")
    print(f"   Model: {args.model or 'default'}")
    print()
    
    if env == 'local':
        launch_local(args.nodes, args.model)
    elif env == 'docker':
        launch_docker(args.nodes, args.model)
    elif env == 'k8s':
        launch_kubernetes(args.nodes, args.model)
    else:
        print(f"Unknown environment: {env}")
        sys.exit(1)

if __name__ == '__main__':
    main()
