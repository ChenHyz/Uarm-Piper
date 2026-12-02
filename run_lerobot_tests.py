"""Run hardware-free collection tests: python run_lerobot_tests.py -v."""
import argparse
import sys
import unittest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()
    # Load only the collection suites; never discover unrelated robot scripts.
    suite = unittest.defaultTestLoader.loadTestsFromNames([
        "piper_teleop.data_collect.lerobot_v3.test_collection",
        "piper_teleop.data_collect.lerobot_v3.test_teleop_adapter",
    ])
    result = unittest.TextTestRunner(verbosity=2 if args.verbose else 1).run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
