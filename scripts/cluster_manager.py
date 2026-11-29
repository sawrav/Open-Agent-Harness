#!/usr/bin/env python3
"""
Cluster Manager - Declarative cluster operations

Manages cluster lifecycle using config/cluster.yaml
"""

import yaml
import json
import subprocess
from pathlib import Path
from typing import Dict, Any

class ClusterManager:
    def __init__(self, config_path='config/cluster.yaml'):
        self.config_path = Path(config_path)
        self.config = self.load_config()
    
    def load_config(self) -> Dict[str, Any]:
        with open(self.config_path) as f:
            return yaml.safe_load(f)
    
    def save_config(self):
        with open(self.config_path, 'w') as f:
            yaml.dump(self.config, f, default_flow_style=False)
    
    def apply(self):
        """Apply configuration to cluster"""
        cluster_cfg = self.config['cluster']
        
        print(f"Applying configuration for {cluster_cfg['name']}")
        print(f"Nodes: {cluster_cfg['nodes']['count']}")
        
        # Update environment variables
        env = cluster_cfg.get('environment', {})
        for k, v in env.items():
            os.environ[k] = str(v)
        
        # Launch based on environment
        nodes = cluster_cfg['nodes']
        self.launch_nodes(nodes)
        
        if cluster_cfg['router']['enabled']:
            self.launch_router(cluster_cfg['router'])
        
        if cluster_cfg['gateway']['enabled']:
            self.launch_gateway(cluster_cfg['gateway'])
    
    def launch_nodes(self, nodes_cfg):
        """Launch vLLM nodes"""
        count = nodes_cfg['count']
        base_port = nodes_cfg['base_port']
        model = nodes_cfg['model']
        
        print(f"Launching {count} nodes...")
        
        # Write upstreams config
        upstreams = [f"http://localhost:{base_port + i}" for i in range(count)]
        upstreams_path = Path('router/upstreams.json')
        upstreams_path.parent.mkdir(exist_ok=True)
        
        with open(upstreams_path, 'w') as f:
            json.dump({
                'upstreams': upstreams,
                'auto_discover': True
            }, f, indent=2)
        
        print(f"Upstreams written to {upstreams_path}")
    
    def launch_router(self, router_cfg):
        """Launch router"""
        print(f"Starting router on port {router_cfg['port']}...")
        # Router starts automatically via orchestrator
    
    def launch_gateway(self, gateway_cfg):
        """Launch gateway"""
        print(f"Starting gateway on port {gateway_cfg['port']}...")
        # Gateway starts automatically via orchestrator
    
    def scale(self, replicas: int):
        """Scale cluster"""
        self.config['cluster']['nodes']['count'] = replicas
        self.save_config()
        
        print(f"Scaling to {replicas} replicas")
        # Trigger rolling update
    
    def status(self):
        """Show cluster status"""
        import requests
        
        print("Cluster Status:")
        print("=" * 50)
        
        # Check router
        try:
            resp = requests.get('http://localhost:8004/stats', timeout=2)
            stats = resp.json()
            print(f"Router: {stats['healthy_nodes']}/{stats['total_nodes']} healthy")
        except:
            print("Router: Not responding")
        
        # Check nodes
        nodes_cfg = self.config['cluster']['nodes']
        for i in range(nodes_cfg['count']):
            port = nodes_cfg['base_port'] + i
            try:
                resp = requests.get(f'http://localhost:{port}/health', timeout=2)
                status = "✅" if resp.status_code == 200 else "❌"
                print(f"Node {i} (port {port}): {status}")
            except:
                print(f"Node {i} (port {port}): ❌")
    
    def destroy(self):
        """Destroy cluster"""
        print("Destroying cluster...")
        subprocess.run(['docker', 'compose', '-f', 'docker-compose.multi.yml', 'down'])
        print("Cluster destroyed")

def main():
    import sys
    import os
    
    manager = ClusterManager()
    
    if len(sys.argv) < 2:
        print("Usage: cluster_manager.py {apply|status|scale|destroy}")
        sys.exit(1)
    
    cmd = sys.argv[1]
    
    if cmd == 'apply':
        manager.apply()
    elif cmd == 'status':
        manager.status()
    elif cmd == 'scale':
        replicas = int(sys.argv[2]) if len(sys.argv) > 2 else 2
        manager.scale(replicas)
    elif cmd == 'destroy':
        manager.destroy()
    else:
        print(f"Unknown command: {cmd}")

if __name__ == '__main__':
    main()
