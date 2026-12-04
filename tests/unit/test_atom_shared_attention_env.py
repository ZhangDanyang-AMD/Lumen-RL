"""CPU tests of actual RayCluster.init and ATOMReplicaManager.create source."""

import ast
import hashlib
import logging
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

ROOT = Path(os.environ.get("ALIGN_LUMENRL_ROOT", Path(__file__).resolve().parents[2]))


def source_class(relative, name):
    path = ROOT / relative
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)
    code = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__", names=[ast.alias(name="annotations")], level=0
            ),
            cls,
        ],
        type_ignores=[],
    )
    env = {
        "os": os,
        "Path": Path,
        "hashlib": hashlib,
        "logger": logging.getLogger(__name__),
        "ray": sys.modules["ray"],
        "ATOMRayServer": object,
    }
    exec(  # noqa: S102 -- execute only inspected repository class AST
        compile(ast.fix_missing_locations(code), str(path), "exec"), env
    )
    return env[name]


class SharedEnvTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "config.json"
        self.path.write_text('{"fixed":true}')
        self.digest = hashlib.sha256(self.path.read_bytes()).hexdigest()
        self.options = []
        self.init_calls = []
        self.initialized = False
        self.job_env = {}
        self.shutdown_calls = 0
        self.ray = ModuleType("ray")
        self.ray.is_initialized = lambda: self.initialized
        self.ray.get_runtime_context = lambda: SimpleNamespace(
            runtime_env=self.job_env, get_job_id=lambda: "test-job"
        )

        def init(**kwargs):
            self.init_calls.append(kwargs)
            self.initialized = True
            self.job_env = kwargs.get("runtime_env", {})

        def shutdown():
            self.shutdown_calls += 1
            self.initialized = False

        self.ray.shutdown = shutdown
        self.ray.init = init
        self.ray.get = lambda x: x
        owner = self

        class Remote:
            def options(self, **kwargs):
                owner.options.append(kwargs)
                return self

            def remote(self, **kwargs):
                return SimpleNamespace(launch=SimpleNamespace(remote=lambda: None))

        self.ray.remote = lambda cls: Remote()
        scheduling = ModuleType("ray.util.scheduling_strategies")
        scheduling.NodeAffinitySchedulingStrategy = lambda **kwargs: kwargs
        self.modules = patch.dict(
            sys.modules, {"ray": self.ray, "ray.util.scheduling_strategies": scheduling}
        )
        self.modules.start()
        self.env = patch.dict(
            os.environ,
            {
                "LUMENRL_ATOM_OP_ALIGNMENT": "1",
                "LUMENRL_ATOM_ATTENTION_CONFIG": str(self.path),
                "LUMENRL_ATOM_ATTENTION_CONFIG_SHA256": self.digest,
                "LUMENRL_ATOM_TRUE_VOCAB_SIZE": "151669",
                "PYTHONPATH": "/isolated/candidate",
            },
        )
        self.env.start()
        self.cluster_cls = source_class(
            "lumenrl/controller/ray_cluster.py", "RayCluster"
        )
        self.manager_cls = source_class(
            "lumenrl/engine/inference/atom_ray_server.py", "ATOMReplicaManager"
        )

    def tearDown(self):
        self.env.stop()
        self.modules.stop()
        self.tmp.cleanup()

    def cluster(self):
        return self.cluster_cls(
            SimpleNamespace(ray_address=None, num_nodes=1, gpus_per_node=0)
        )

    def manager(self):
        wg = SimpleNamespace(
            num_workers=4,
            execute_all_sync=lambda name: [
                {"node_id": "cpu-node", "gpu_ids": []} for _ in range(4)
            ],
        )
        m = self.manager_cls(
            wg, "/unused/no-model", {"tensor_parallel_size": 1, "enforce_eager": True}
        )
        m._get_true_vocab_size = lambda: 151669
        m._engine_kwargs_for_replica = lambda rank, job: dict(m.engine_kwargs)
        return m

    def test_new_job_and_four_replicas_explicitly_receive_contract(self):
        self.cluster().init()
        self.manager().create()
        expected = self.init_calls[0]["runtime_env"]["env_vars"]
        for key in (
            "LUMENRL_ATOM_OP_ALIGNMENT",
            "LUMENRL_ATOM_ATTENTION_CONFIG",
            "LUMENRL_ATOM_ATTENTION_CONFIG_SHA256",
            "PYTHONPATH",
        ):
            self.assertEqual(expected[key], os.environ[key])
            self.assertTrue(
                all(
                    o["runtime_env"]["env_vars"][key] == expected[key]
                    for o in self.options
                )
            )
        self.assertEqual(len(self.options), 4)
        self.assertTrue(all(o["num_gpus"] == 0 for o in self.options))

    def test_missing_path_sha_and_bad_file_fail_before_actor_creation(self):
        for key in (
            "LUMENRL_ATOM_ATTENTION_CONFIG",
            "LUMENRL_ATOM_ATTENTION_CONFIG_SHA256",
        ):
            with patch.dict(os.environ, {key: ""}):
                with self.assertRaises(RuntimeError):
                    self.cluster().init()
                with self.assertRaises(RuntimeError):
                    self.manager().create()
        self.path.write_text("modified")
        with self.assertRaises(RuntimeError):
            self.cluster().init()
        with self.assertRaises(RuntimeError):
            self.manager().create()
        self.assertEqual(self.options, [])
        self.assertEqual(self.init_calls, [])

    def test_existing_job_conflict_rejected_without_reinit(self):
        self.initialized = True
        self.job_env = {"env_vars": {"UNRELATED": "keep"}}
        with self.assertRaises(RuntimeError):
            self.cluster().init()
        self.assertEqual(self.init_calls, [])
        self.assertEqual(self.job_env, {"env_vars": {"UNRELATED": "keep"}})

    def test_existing_matching_job_preserves_unrelated_env(self):
        self.cluster().init()
        self.job_env["env_vars"]["UNRELATED"] = "keep"
        count = len(self.init_calls)
        self.cluster().init()
        self.assertEqual(len(self.init_calls), count)
        self.assertEqual(self.job_env["env_vars"]["UNRELATED"], "keep")

    def test_borrowed_alignment_job_is_not_shutdown_and_rechecks_env(self):
        owner = self.cluster()
        owner.init()
        borrower = self.cluster()
        borrower.init()
        self.job_env["env_vars"]["LUMENRL_ATOM_ATTENTION_CONFIG_SHA256"] = "changed"
        with self.assertRaises(RuntimeError):
            borrower.init()
        borrower.shutdown()
        self.assertEqual(self.shutdown_calls, 0)
        self.assertTrue(self.initialized)
        owner.shutdown()
        self.assertEqual(self.shutdown_calls, 1)

    def test_default_off_keeps_legacy_shutdown(self):
        os.environ["LUMENRL_ATOM_OP_ALIGNMENT"] = "0"
        self.initialized = True
        cluster = self.cluster()
        cluster.init()
        cluster.shutdown()
        self.assertEqual(self.shutdown_calls, 1)

    def test_default_off_does_not_read_config_or_add_job_runtime_env(self):
        os.environ["LUMENRL_ATOM_OP_ALIGNMENT"] = "0"
        os.environ["LUMENRL_ATOM_ATTENTION_CONFIG"] = "/missing"
        with patch.object(
            Path, "read_bytes", side_effect=AssertionError("off path reads config")
        ):
            self.cluster().init()
            self.manager().create()
        self.assertNotIn("runtime_env", self.init_calls[0])
        self.assertEqual(len(self.options), 4)

    def test_replica_environment_drift_rejected_before_next_creation(self):
        m = self.manager()
        original = m._engine_kwargs_for_replica

        def alter(rank, job):
            result = original(rank, job)
            if rank == 0:
                os.environ["LUMENRL_ATOM_ATTENTION_CONFIG_SHA256"] = "changed"
            return result

        m._engine_kwargs_for_replica = alter
        with self.assertRaises(RuntimeError):
            m.create()
        self.assertEqual(len(self.options), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
