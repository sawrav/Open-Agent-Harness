"""
router/prefix_router_v2.py
Enhanced prefix-aware routing with auto-discovery, health checks, and dynamic scaling.

This version reduces setup complexity by:
- Auto-discovering nodes from upstreams.json
- Automatic health checking
- Hot-reloading configuration
- Built-in metrics
"""

from typing import List, Dict, Optional
import hashlib
import json
import time
import requests
from pathlib import Path
from dataclasses import dataclass
from fastapi import FastAPI
from fastapi.responses import JSONResponse
import uvicorn

@dataclass
class Node:
    url: str
    healthy: bool = True
    last_check: float = 0
    latency: float = 0
    request_count: int = 0
    error_count: int = 0
    
    @property
    def health_score(self) -> float:
        """Calculate health score for routing decisions"""
        if not self.healthy:
            return 0
        # Prefer nodes with low error rate and latency
        error_rate = self.error_count / max(self.request_count, 1)
        return max(0, 1.0 - error_rate - (self.latency / 10.0))


class PrefixRouterV2:
    def __init__(self, upstreams_file: str = "router/upstreams.json", health_check_interval: int = 10):
        self.upstreams_file = Path(upstreams_file)
        self.health_check_interval = health_check_interval
        self.nodes: Dict[str, Node] = {}
        self.last_reload = 0
        self.load_config()
    
    def load_config(self):
        """Load configuration with hot-reload support"""
        try:
            if not self.upstreams_file.exists():
                return
            
            # Hot-reload if file changed
            mtime = self.upstreams_file.stat().st_mtime
            if mtime <= self.last_reload:
                return
            
            with open(self.upstreams_file) as f:
                data = json.load(f)
            
            upstreams = data.get("upstreams", [])
            self.last_reload = mtime
            
            # Update nodes
            current_urls = set(upstreams)
            existing_urls = set(self.nodes.keys())
            
            # Add new nodes
            for url in current_urls - existing_urls:
                self.nodes[url] = Node(url=url)
            
            # Remove old nodes
            for url in existing_urls - current_urls:
                del self.nodes[url]
                
        except Exception as e:
            print(f"Warning: Could not load upstreams: {e}")
    
    def health_check(self):
        """Perform health checks on all nodes"""
        for url, node in self.nodes.items():
            try:
                start = time.time()
                resp = requests.get(f"{url}/health", timeout=2)
                latency = time.time() - start
                
                node.healthy = resp.status_code == 200
                node.latency = latency
                node.last_check = time.time()
                
                if node.healthy:
                    node.request_count += 1
            except:
                node.healthy = False
                node.error_count += 1
    
    def route(self, prefix_hash: int, request_count: int = 0) -> Optional[str]:
        """Route request using consistent hashing with health awareness"""
        self.load_config()
        
        healthy_nodes = [n for n in self.nodes.values() if n.healthy]
        if not healthy_nodes:
            return None
        
        # Consistent hashing
        if len(healthy_nodes) > 1:
            idx = int(
                hashlib.sha256(str(prefix_hash).encode()).hexdigest(),
                16,
            ) % len(healthy_nodes)
            selected = healthy_nodes[idx]
        else:
            selected = healthy_nodes[0]
        
        selected.request_count += 1
        return selected.url
    
    def add_node(self, url: str):
        """Dynamically add a node"""
        if url not in self.nodes:
            self.nodes[url] = Node(url=url)
            self._save_config()
    
    def remove_node(self, url: str):
        """Dynamically remove a node"""
        if url in self.nodes:
            del self.nodes[url]
            self._save_config()
    
    def _save_config(self):
        """Save current configuration to file"""
        try:
            data = {
                "upstreams": list(self.nodes.keys()),
                "last_update": time.time()
            }
            with open(self.upstreams_file, 'w') as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            print(f"Warning: Could not save config: {e}")
    
    def get_stats(self) -> Dict:
        """Get routing statistics"""
        return {
            "total_nodes": len(self.nodes),
            "healthy_nodes": sum(1 for n in self.nodes.values() if n.healthy),
            "nodes": [
                {
                    "url": n.url,
                    "healthy": n.healthy,
                    "latency": n.latency,
                    "requests": n.request_count,
                    "errors": n.error_count,
                    "health_score": n.health_score
                }
                for n in self.nodes.values()
            ]
        }


# FastAPI app
app = FastAPI(title="Prefix Router v2")
router = PrefixRouterV2()

@app.get("/health")
async def health():
    return {"status": "ok"}

@app.get("/stats")
async def stats():
    return JSONResponse(router.get_stats())

@app.post("/nodes")
async def add_node(url: str):
    router.add_node(url)
    return {"status": "added", "url": url}

@app.delete("/nodes/{url:path}")
async def remove_node(url: str):
    router.remove_node(url)
    return {"status": "removed", "url": url}

@app.post("/route")
async def route(prefix_hash: int):
    url = router.route(prefix_hash)
    if url:
        return {"url": url}
    return JSONResponse({"error": "no healthy nodes"}, status_code=503)

# Background health checker
import asyncio

async def health_checker():
    while True:
        router.health_check()
        await asyncio.sleep(router.health_check_interval)

@app.on_event("startup")
async def startup():
    asyncio.create_task(health_checker())

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8004)
