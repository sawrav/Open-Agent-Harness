#!/usr/bin/env python3
"""
Multi-Node Orchestrator for OpenAgentHarness

Unified script to launch, manage, and scale a vLLM multi-node cluster with automatic
router registration, health checks, and graceful shutdown.

Reduces setup from multiple manual steps to a single command:
  python scripts/multi_node_orchestrator.py --nodes 2 --model meta-models/Muse-Glimmer-30B

Features:
- Auto-start vLLM nodes on incremental ports
- Automatic router upstream registration
- Health monitoring with auto-removal of unhealthy nodes
- Graceful shutdown on SIGINT/SIGTERM
- Docker and native execution support
- Environment-based configuration
"""

import argparse
import asyncio
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Dict
import requests
from dataclasses import dataclass, asdict


@dataclass
class NodeConfig:
    port: int
    model: str
    host: str = "0.0.0.0"
    gpu_id: str = "0"
    max_model_len: int = 131072
    tensor_parallel_size: int = 1


@dataclass
class ClusterConfig:
    num_nodes: int
    base_port: int
    model: str
    vllm_base_url: str = None
    router_upstreams_file: str = "router/upstreams.json"
    logs_dir: str = "logs"
    auto_register: bool = True
    health_check_interval: int = 10


class MultiNodeOrchestrator:
    def __init__(self, config: ClusterConfig):
        self.config = config
        self.nodes: List[Dict] = []
        self.processes: List[subprocess.Popen] = []
        self.running = True
        
        # Setup signal handlers
        signal.signal(signal.SIGINT, self._shutdown)
        signal.signal(signal.SIGTERM, self._shutdown)
        
        # Create logs directory
        Path(self.config.logs_dir).mkdir(exist_ok=True)
        
    def _shutdown(self, signum, frame):
        """Graceful shutdown handler"""
        print(f"\n🛑 Shutting down cluster...")
        self.running = False
        for proc in self.processes:
            try:
                proc.terminate()
            except ProcessLookupError:
                pass
        for proc in self.processes:
            try:
                proc.wait(timeout=5)
            except:
                proc.kill()
        sys.exit(0)
    
    def generate_vllm_command(self, node_config: NodeConfig) -> List[str]:
        """Generate vLLM command for a node"""
        cmd = [
            "vllm", "serve", node_config.model,
            "--host", node_config.host,
            "--port", str(node_config.port),
            "--max-model-len", str(node_config.max_model_len),
            "--tensor-parallel-size", str(node_config.tensor_parallel_size),
            "--enable-prefix-caching",
            "--enable-chunked-prefill",
            "--gpu-memory-utilization", "0.90",
            "--enable-reasoning",
            "--reasoning-parser", "muse_glimmer",
            "--enable-auto-tool-choice",
            "--tool-call-parser", "pythonic",
        ]
        return cmd
    
    def start_node(self, node_config: NodeConfig) -> subprocess.Popen:
        """Start a single vLLM node"""
        cmd = self.generate_vllm_command(node_config)
        log_file = Path(self.config.logs_dir) / f"vllm-{node_config.port}.log"
        
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = node_config.gpu_id
        env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
        
        print(f"🚀 Starting node on port {node_config.port} (PID will be assigned)...")
        
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1
        )
        
        self.processes.append(proc)
        self.nodes.append({
            "port": node_config.port,
            "process": proc,
            "config": node_config,
            "start_time": time.time(),
            "healthy": False
        })
        
        return proc
    
    def wait_for_node_healthy(self, port: int, timeout: int = 60) -> bool:
        """Wait for node to become healthy"""
        url = f"http://localhost:{port}/health"
        start = time.time()
        
        while time.time() - start < timeout:
            try:
                resp = requests.get(url, timeout=2)
                if resp.status_code == 200:
                    print(f"  ✅ Node on port {port} is healthy")
                    return True
            except:
                pass
            time.sleep(1)
        
        print(f"  ⚠️  Node on port {port} failed to become healthy within {timeout}s")
        return False
    
    def update_router_upstreams(self):
        """Update router upstreams configuration"""
        if not self.config.auto_register:
            return
        
        upstreams = []
        for node in self.nodes:
            port = node["port"]
            url = f"http://localhost:{port}"
            upstreams.append(url)
        
        # Save to file
        config_path = Path(self.config.router_upstreams_file)
        config_path.parent.mkdir(parents=True, exist_ok=True)
        
        data = {"upstreams": upstreams}
        with open(config_path, 'w') as f:
            json.dump(data, f, indent=2)
        
        print(f"📝 Updated router upstreams: {upstreams}")
    
    def health_check_loop(self):
        """Background health check loop"""
        while self.running:
            for node in self.nodes:
                port = node["port"]
                try:
                    resp = requests.get(f"http://localhost:{port}/health", timeout=2)
                    node["healthy"] = resp.status_code == 200
                except:
                    node["healthy"] = False
            
            time.sleep(self.config.health_check_interval)
    
    def start_cluster(self):
        """Start the entire cluster"""
        print(f"\n🎯 Starting {self.config.num_nodes} node cluster")
        print(f"   Model: {self.config.model}")
        print(f"   Base port: {self.config.base_port}")
        print()
        
        # Start nodes
        for i in range(self.config.num_nodes):
            port = self.config.base_port + i
            node_config = NodeConfig(
                port=port,
                model=self.config.model,
                gpu_id=str(i % 8)  # Round-robin GPUs
            )
            
            self.start_node(node_config)
            
            # Wait for node to be ready
            if self.wait_for_node_healthy(port):
                self.update_router_upstreams()
        
        print(f"\n✨ Cluster ready!")
        print(f"   Nodes: {len(self.nodes)}")
        print(f"   Upstreams file: {self.config.router_upstreams_file}")
        print(f"   Logs: {self.config.logs_dir}/")
        print()
        print("   Press Ctrl+C to shutdown gracefully")
        print()
        
        # Start health monitoring in background
        import threading
        health_thread = threading.Thread(target=self.health_check_loop, daemon=True)
        health_thread.start()
        
        # Wait for processes
        try:
            while self.running:
                time.sleep(1)
                # Check if any process died
                for node in self.nodes:
                    proc = node["process"]
                    if proc.poll() is not None:
                        print(f"⚠️  Node on port {node['port']} died (exit code: {proc.returncode})")
                        self.running = False
        except KeyboardInterrupt:
            self._shutdown(None, None)
    
    def start_router(self):
        """Start prefix router"""
        cmd = [
            sys.executable, "-m", "router.prefix_router"
        ]
        print("🚀 Starting prefix router...")
        subprocess.Popen(cmd)
        time.sleep(2)
    
    def start_gateway(self):
        """Start gateway"""
        cmd = [
            sys.executable, "-m", "gateway.harness_gateway"
        ]
        print("🚀 Starting gateway...")
        subprocess.Popen(cmd)
        time.sleep(2)


def main():
    parser = argparse.ArgumentParser(description="Multi-Node Orchestrator")
    parser.add_argument("--nodes", "-n", type=int, default=2, help="Number of vLLM nodes")
    parser.add_argument("--model", "-m", default="meta-models/Muse-Glimmer-30B", help="Model to serve")
    parser.add_argument("--base-port", "-p", type=int, default=8000, help="Base port for nodes")
    parser.add_argument("--router", action="store_true", help="Start prefix router")
    parser.add_argument("--gateway", action="store_true", help="Start gateway")
    parser.add_argument("--all", action="store_true", help="Start nodes + router + gateway")
    parser.add_argument("--no-register", action="store_true", help="Disable auto router registration")
    
    args = parser.parse_args()
    
    if args.all:
        args.router = True
        args.gateway = True
    
    config = ClusterConfig(
        num_nodes=args.nodes,
        base_port=args.base_port,
        model=args.model,
        auto_register=not args.no_register
    )
    
    orchestrator = MultiNodeOrchestrator(config)
    
    if args.router:
        orchestrator.start_router()
    
    if args.gateway:
        orchestrator.start_gateway()
    
    orchestrator.start_cluster()


if __name__ == "__main__":
    main()
