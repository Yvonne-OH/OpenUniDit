"""Static per-attempt rendezvous for an IB Guard allocation with excluded pods."""
import json
import os
from pathlib import Path
import sys


def layout(env):
    path = Path(env["GIGA_RUN_LOG_DIR"])
    members = json.loads((path / "ib_members.json").read_text())
    rank = int(env["GIGA_NODE_RANK"])
    nodes = int(env["NNODES"])
    # Supervisors started before the static launcher was deployed already
    # export logical ranks and persist the ordered membership on each retry.
    if not isinstance(members, list) or not 0 <= rank < len(members):
        raise ValueError(f"Invalid IB Guard rank {rank} for {members}")
    physical = int(env["IB_GUARD_PHYSICAL_RANK"]) if "IB_GUARD_STATIC" in env else members[rank]
    if (any(type(i) is not int or i < 0 for i in members) or
            sorted(set(members)) != members or len(members) != nodes or
            members[rank] != physical or
            int(env["NODE_RANK"]) != rank or path.name != env["GIGA_RUN_ID"]):
        raise ValueError(f"Inconsistent IB Guard membership for pod {physical}, rank {rank}: {members}")
    return physical, rank, nodes


def launch(env, args):
    physical, rank, nodes = layout(env)
    os.environ["IB_GUARD_PHYSICAL_RANK"] = str(physical)
    # The platform's torchrun plugin assigns ranks from pod names, including
    # holes. Use the underlying local agent and the guard's static membership.
    from torch.distributed.elastic.agent.server.api import WorkerSpec
    from torch.distributed.elastic.agent.server.local_elastic_agent import LocalElasticAgent
    from torch.distributed.elastic.multiprocessing import DefaultLogsSpecs
    from torch.distributed.elastic.rendezvous.static_tcp_rendezvous import StaticTCPRendezvous

    addr, port = env["MASTER_ADDR"], int(env["MASTER_PORT"])
    local_size = int(env["NPROC_PER_NODE"])
    handler = StaticTCPRendezvous(addr, port, rank, nodes, env["GIGA_RUN_ID"], timeout=600)
    spec = WorkerSpec(role="default", local_world_size=local_size, entrypoint=sys.executable,
                      args=("-u", *args), rdzv_handler=handler, master_addr=addr,
                      master_port=port, max_restarts=0)
    print(f"IB_STATIC pod={physical} node_rank={rank}/{nodes} "
          f"world_size={nodes * local_size} run={env['GIGA_RUN_ID']}", flush=True)
    # IB Guard owns group-wide drain/retry. Never restart one pod independently.
    agent = LocalElasticAgent(spec=spec, logs_specs=DefaultLogsSpecs())
    try:
        result = agent.run()
        if result.is_failed():
            raise RuntimeError(f"IB_STATIC failed on pod {physical}: {result.failures}")
    finally:
        handler.shutdown()


if __name__ == "__main__":
    launch(os.environ, sys.argv[1:])
