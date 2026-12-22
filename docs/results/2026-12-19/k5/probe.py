import sys
sys.path.insert(0, "src")
from rlsched.envs import load_yaml, make_env
from rlsched.schedulers.decima import make_decima
from spark_sched_sim.wrappers import StochasticTimeLimit
cfg = load_yaml("results/train/decima_smoke/seed0/config.yaml")
agent = make_decima(10, None, cfg["agent"])
env = agent.env_wrapper_cls(StochasticTimeLimit(make_env(cfg["env"]), cfg["env"]["mean_time_limit"]))
obs, _ = env.reset(seed=0)
print("edge_links dtype", obs["dag_batch"].edge_links.dtype, flush=True)
agent.schedule(obs)
print("First action OK")
