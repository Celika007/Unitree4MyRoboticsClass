"""Check both public launchers without opening a camera or starting z1_ctrl."""
from contextlib import redirect_stderr
import io
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from robot_chat import parse_args


ROOT = Path(__file__).resolve().parents[2]


class TestChatEntrypoints(unittest.TestCase):
    def launch(self, script, *options):
        with TemporaryDirectory() as home:
            # Print the exact argument vector instead of running the GUI.
            python = Path(home)/".local/share/z1-open-vla/bin/python"
            python.parent.mkdir(parents=True)
            python.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
            python.chmod(0o755)
            probe = Path(home)/"pgrep"
            probe.write_text('#!/bin/bash\ntouch "$HOME/checked_controller"\nexit 0\n')
            probe.chmod(0o755)
            result = subprocess.run([ROOT/script, *options], cwd=home,
                                    env=dict(os.environ, HOME=home, PATH=home+":"+os.environ["PATH"]),
                                    text=True, capture_output=True, check=True)
            argv = result.stdout.splitlines()
            self.assertEqual(argv[0], "experiments/sim2real/robot_chat.py")
            self.assertEqual((Path(home)/"checked_controller").exists(), script == "qwen_real.sh")
            return parse_args(argv[1:])

    def test_sim_openmv_without_arm(self):
        args = self.launch("qwen_sim.sh")
        self.assertTrue(args.sim and args.parcel and args.rotate180)
        self.assertFalse(args.real or args.manual)
        self.assertEqual(args.controller, "auto")
        from link import Link
        with patch("link.socket.socket", side_effect=AssertionError("simulation opened a socket")):
            self.assertIsNone(Link(None, demo=not args.real).port)

    def test_real_manual_openmv(self):
        args = self.launch("qwen_real.sh", "--controller", "servo")
        self.assertTrue(args.real and args.manual and args.parcel and args.rotate180)
        self.assertEqual(args.controller, "servo")

    def test_real_4b_manual_servo(self):
        args = self.launch("qwen_real.sh", "--model", "4b", "--record")
        self.assertTrue(args.real and args.manual and args.parcel and args.record)
        self.assertEqual((args.model, args.controller), ("4b", "servo"))
        self.assertIsNone(args.instruction)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.launch("qwen_real.sh", "--model", "4b", "--controller", "action-head")

    def test_hover_only_is_scoped_to_manual_4b_camera(self):
        args = self.launch("qwen_real.sh","--model","4b","--hover-only","--record")
        self.assertTrue(args.real and args.manual and args.hover_only and args.record)
        for flags in (["--sim"],["--real","--model","4b","--manual"],
                      ["--real","--model","4b","--parcel"],["--real","--parcel","--manual"]):
            with redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                parse_args(flags+["--hover-only"])

    def test_follow_yellow_is_scoped_to_manual_real_camera(self):
        args = self.launch("qwen_real.sh", "--model", "4b", "--follow-yellow", "--record")
        self.assertTrue(args.real and args.manual and args.parcel and args.follow_yellow)
        self.assertEqual((args.model, args.controller), ("4b", "servo"))
        self.assertAlmostEqual(args.follow_rate, 20.)
        args = self.launch("qwen_real.sh", "--model", "4b", "--follow-yellow",
                           "--follow-rate", "28")
        self.assertAlmostEqual(args.follow_rate, 28.)
        for flags in (["--sim"], ["--real", "--manual"], ["--real", "--parcel"],
                      ["--real", "--manual", "--parcel", "--hover-only"],
                      ["--real", "--manual", "--parcel", "--follow-rate", "50"]):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_args(["robot_chat.py", *flags, "--follow-yellow"])

    def test_servo_goal_does_not_request_model_features(self):
        from task_policy import TaskPolicy
        policy = TaskPolicy.__new__(TaskPolicy)
        policy.group, policy.history = "A2.0", []
        context = {"mode": "real_z1", "controller": "servo"}
        plan = {"skill": "move", "delta_cm": [0, 0, .5]}
        reply, features, branch = policy.finish_task(None, "末端抬高5毫米", context,
                                                      {"reply": "", "plan": plan})
        self.assertEqual(reply["plan"], plan)
        self.assertIsNone(features)
        self.assertIsNone(branch)
        self.assertNotIn("weights", vars(policy))

    def test_sim_rejects_hardware_override(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
            self.launch("qwen_sim.sh", "--real")
        self.assertEqual(exc.exception.code, 2)
