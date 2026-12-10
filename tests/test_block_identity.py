# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SZL Holdings
"""F2-T1 tests: content-addressed KV block identity. Torch-free on purpose."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "torch-ext"))

import szl_block_kv._blockid as bid  # noqa: E402


def _block(**overrides):
    block = {
        "tenant_policy": "estate-default",
        "model_hash": "a" * 64,
        "adapter_hash": "b" * 64,
        "layer": 3,
        "token_range_hash": "c" * 64,
        "rope_position": 128,
        "dtype": "float16",
        "kernel_version": "v1",
    }
    block.update(overrides)
    return block


def _key(**overrides):
    block = _block(**overrides)
    return bid.block_key(
        block["tenant_policy"], block["model_hash"], block["adapter_hash"],
        block["layer"], block["token_range_hash"], block["rope_position"],
        block["dtype"], block["kernel_version"],
    )


class IdentityTests(unittest.TestCase):
    def test_deterministic(self):
        self.assertEqual(_key(), _key())

    def test_every_field_matters(self):
        base = _key()
        variants = {
            "tenant_policy": "other-tenant",
            "model_hash": "d" * 64,
            "adapter_hash": "e" * 64,
            "layer": 4,
            "token_range_hash": "f" * 64,
            "rope_position": 129,
            "dtype": "fp32",
            "kernel_version": "v2",
        }
        for field_name, value in variants.items():
            self.assertNotEqual(_key(**{field_name: value}), base, field_name)

    def test_dtype_aliases_unify(self):
        self.assertEqual(_key(dtype="float16"), _key(dtype="fp16"))
        self.assertEqual(_key(dtype="bfloat16"), _key(dtype="bf16"))

    def test_unknown_dtype_fail_closed(self):
        with self.assertRaises(bid.AmbiguousIdentityError):
            _key(dtype="int128")

    def test_bad_hash_fail_closed(self):
        with self.assertRaises(bid.AmbiguousIdentityError):
            _key(model_hash="short")

    def test_missing_field_fail_closed(self):
        cache = bid.BlockAdmissionCache()
        block = _block()
        block["layer"] = None
        with self.assertRaises(bid.AmbiguousIdentityError):
            cache.admit(block)
        block2 = {k: v for k, v in _block().items() if k != "dtype"}
        with self.assertRaises(bid.AmbiguousIdentityError):
            cache.admit(block2)

    def test_bool_layer_fail_closed(self):
        with self.assertRaises(bid.AmbiguousIdentityError):
            _key(layer=True)


class AdmissionTests(unittest.TestCase):
    def test_dedupe_exact_only(self):
        cache = bid.BlockAdmissionCache()
        k1, s1 = cache.admit(_block())
        k2, s2 = cache.admit(_block())
        self.assertEqual((s1, s2), ("ADMITTED", "DEDUPED"))
        self.assertEqual(k1, k2)
        self.assertEqual(len(cache), 1)

    def test_same_content_different_policy_not_deduped(self):
        cache = bid.BlockAdmissionCache()
        k1, s1 = cache.admit(_block())
        k2, s2 = cache.admit(_block(tenant_policy="other-tenant"))
        self.assertEqual((s1, s2), ("ADMITTED", "ADMITTED"))
        self.assertNotEqual(k1, k2)
        self.assertEqual(len(cache), 2)

    def test_recomputed_key_each_admit(self):
        cache = bid.BlockAdmissionCache()
        _, s1 = cache.admit(_block())
        _, s2 = cache.admit(_block(layer=7))
        _, s3 = cache.admit(_block(layer=7))
        self.assertEqual((s1, s2, s3), ("ADMITTED", "ADMITTED", "DEDUPED"))


class ContentHashTests(unittest.TestCase):
    def test_token_range_hash_content_sensitive(self):
        self.assertEqual(bid.token_range_hash([1, 2, 3]), bid.token_range_hash([1, 2, 3]))
        self.assertNotEqual(bid.token_range_hash([1, 2, 3]), bid.token_range_hash([1, 2, 4]))

    def test_token_range_hash_usable_as_identity(self):
        h = bid.token_range_hash([1, 2, 3])
        self.assertEqual(_key(token_range_hash=h), _key(token_range_hash=h))


class SelfcheckTests(unittest.TestCase):
    def test_selfcheck_ok(self):
        self.assertTrue(bid.selfcheck()["ok"])


if __name__ == "__main__":
    unittest.main()
