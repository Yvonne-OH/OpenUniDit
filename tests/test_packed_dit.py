"""Run with python -m unittest discover -s tests -p test_packed_dit.py."""
import os
import unittest
from pathlib import Path

import yaml
from collections import defaultdict

import torch

from models.giga_transformer import GigaExpTransformer
from models.model_factory import build_diffusion_model


def model_pair(checkpoint=False, final=True, reference=False):
    args = dict(in_channels=4, out_channels=4, dim=64, text_dim=16, heads=2,
                layers=3, ffn_dim=96, rope_axes_dims=(8, 8, 8, 8),
                adaln_type="basis", adaln_rank=8, text_trans=dict(layers=2),
                activation_checkpointing=checkpoint, activation_checkpointing_ratio=0.65,
                final_image_only=final, reference_conditioning=reference)
    dense = GigaExpTransformer(**args)
    # Exercise both refiner residuals even at initialization.
    for block in dense.text_refiner.blocks:
        torch.nn.init.normal_(block.proj.weight, std=0.02)
        torch.nn.init.normal_(block.ffn_down.weight, std=0.02)
    packed = GigaExpTransformer(**args, packed_dit=True)
    packed.load_state_dict(dense.state_dict(), strict=True)
    return dense, packed


class PackedDiTTest(unittest.TestCase):
    def compare_case(self, lengths, checkpoint, final, reference, gaps=False, unmasked=False):
        torch.manual_seed(901)
        b, width = len(lengths), max(1, max(lengths))
        latents = torch.randn(b, 4, 1, 3, 4)
        noise = torch.randn_like(latents)
        sigma = torch.linspace(0.01, 0.92, b)
        xt = torch.lerp(latents, noise, sigma.view(b, 1, 1, 1, 1))
        text = torch.randn(b, width, 16)
        mask = torch.arange(width)[None] < torch.tensor(lengths)[:, None]
        if gaps:
            mask = mask.roll(2, 1)
        refs = [torch.randn(b, 4, 1, 2, 2), torch.randn(b, 4, 1, 1, 3)] if reference else []
        device = torch.device(os.environ.get("PACKED_TEST_DEVICE", "cpu"))
        dtype = torch.bfloat16 if device.type == "cuda" or os.environ.get("PACKED_TEST_BF16") else torch.float32
        dense, packed = model_pair(checkpoint, final, reference)
        dense.to(device, dtype)
        packed.to(device, dtype)
        xt, text = xt.to(device, dtype), text.to(device, dtype)
        mask, sigma = mask.to(device), sigma.to(device)
        noise, latents = noise.to(device), latents.to(device)
        refs = [v.to(device, dtype) for v in refs]
        outputs, losses, inputs, row_counts = [], [], [], []
        for net in (dense, packed):
            rows = defaultdict(list)
            handles = []
            for name in ("text_in", "text_refiner.blocks.0.qkv", "blocks.0.qkv", "blocks.0.out",
                         "blocks.0.ff.0", "blocks.2.qkv", "blocks.2.out", "blocks.2.ff.0"):
                def count(module, args, key=name):
                    rows[key].append(args[0].numel() // args[0].shape[-1])
                handles.append(net.get_submodule(name).register_forward_pre_hook(count))
            x, txt, *current_refs = [v.detach().clone().requires_grad_() for v in [xt, text, *refs]]
            pred = net(x, sigma * 1000, txt, None if unmasked else mask,
                       reference_latents=current_refs)
            for handle in handles:
                handle.remove()
            loss = (pred.float() - (noise - latents)).square().flatten(1).mean(1).sum() / b
            loss.backward()
            outputs.append(pred.detach())
            losses.append(loss.detach())
            inputs.append([v.grad for v in [x, txt, *current_refs]])
            row_counts.append(dict(rows))
        errors = {}
        def close(a, b_grad, group="input"):
            diff = (a.float() - b_grad.float()).abs()
            max_abs = diff.max().item()
            errors[group] = max(errors.get(group, 0.0), max_abs)
            if dtype == torch.bfloat16:
                # Different BF16 matmul tilings and attention kernels round differently.
                rms = diff.square().mean().sqrt()
                ref = a.float().square().mean().sqrt()
                self.assertLessEqual(rms.item(), 0.04 * ref.item() + 8e-5, group)
                self.assertLessEqual(max_abs, 0.10 * a.float().abs().max().item() + 8e-4, group)
            else:
                torch.testing.assert_close(a, b_grad, atol=8e-6, rtol=2e-5)
        close(*outputs, group="output")
        close(*losses, group="loss")
        for a, b_grad in zip(*inputs):
            close(a, b_grad)
        for name, p in dense.named_parameters():
            other = packed.get_parameter(name)
            self.assertIsNotNone(p.grad, name)
            close(p.grad, other.grad, group="parameter_grad")
        for net in (dense, packed):
            torch.optim.SGD(net.parameters(), lr=0.03).step()
        for p, q in zip(dense.parameters(), packed.parameters()):
            close(p, q, group="updated_parameter")
        if os.environ.get("PACKED_TEST_METRICS"):
            print("lengths", lengths, "checkpoint", checkpoint, "max_abs", errors,
                  "linear_rows_dense_packed", row_counts, flush=True)
        visual = 12 + (7 if reference else 0)
        for rows, text_rows in zip(row_counts, (b * width, sum(lengths))):
            for key, values in rows.items():
                expected = text_rows if key.startswith("text") else b * visual + text_rows
                if final and key in ("blocks.2.out", "blocks.2.ff.0"):
                    expected = b * 12
                self.assertEqual(values, [expected], key)

    def test_forward_backward_and_update(self):
        for ckpt in (False, True):
            for case in (([0, 1, 63], True, True, True, False),
                         ([5, 5], False, False, False, True),
                         ([0, 0], True, False, False, False)):
                lengths, final, ref, gaps, unmasked = case
                with self.subTest(lengths=lengths, checkpoint=ckpt, final=final):
                    self.compare_case(lengths, ckpt, final, ref, gaps, unmasked)

    def test_fused_ops_config(self):
        with torch.device("meta"):
            with self.assertRaisesRegex(ValueError, "requires packed_dit"):
                GigaExpTransformer(fused_ops=True)
            with self.assertRaisesRegex(TypeError, "must be a boolean"):
                GigaExpTransformer(fused_ops="false")
        _, packed = model_pair()
        self.assertFalse(packed.fused_ops)

    def test_training_configs_dispatch(self):
        root = Path(__file__).resolve().parents[1]
        for suffix in ("tar", "t2i_ref2i_tar"):
            cfg = yaml.safe_load((root / "configs" / f"stage_1_5b_qwen35_9b_{suffix}.yaml").read_text())
            # 生产配置默认值可能是 true；两种模式都显式构造后再核对派发表。
            cfg["model"].update(packed_dit=False, fused_ops=False)
            with torch.device("meta"):
                dense = build_diffusion_model(cfg)
                cfg["model"].update(packed_dit=True, fused_ops=True)
                packed = build_diffusion_model(cfg)
                self.assertFalse(dense.packed_dit)
                self.assertTrue(packed.packed_dit)
                self.assertTrue(packed.fused_ops)
                self.assertTrue(all(b.fused_ops for b in packed.blocks))
                if packed.text_trans is not None:
                    self.assertTrue(all(b.fused_ops for b in packed.text_refiner.blocks))
                self.assertEqual(dense.semantic_metadata(), packed.semantic_metadata())
                self.assertEqual({k: v.shape for k,v in dense.state_dict().items()},
                                 {k: v.shape for k,v in packed.state_dict().items()})
            # Same configuration entry point with reduced dimensions permits real forwards.
            cfg["model"].update(dim=64, heads=2, layers=2, ffn_dim=128, text_dim=16,
                                rope_axes_dims=[8]*4, text_trans={"layers": 2, "heads": 2})
            cfg["model"].update(packed_dit=False, fused_ops=False)
            dense = build_diffusion_model(cfg)
            cfg["model"].update(packed_dit=True, fused_ops=True)
            packed = build_diffusion_model(cfg)
            packed.load_state_dict(dense.state_dict(), strict=True)
            inputs = (torch.randn(2, 48, 1, 2, 3), torch.rand(2), torch.randn(2, 7, 16),
                      torch.arange(7)[None] < torch.tensor([7, 2])[:, None])
            torch.testing.assert_close(dense(*inputs), packed(*inputs), atol=8e-6, rtol=2e-5)

    def test_isolation_and_features(self):
        torch.manual_seed(40)
        dense, packed = model_pair(checkpoint=True, reference=True)
        x, t, txt = torch.randn(3, 4, 1, 2, 3), torch.rand(3), torch.randn(3, 6, 16)
        mask = torch.arange(6)[None] < torch.tensor([6, 1, 0])[:, None]
        device = torch.device(os.environ.get("PACKED_TEST_DEVICE", "cpu"))
        dtype = torch.bfloat16 if device.type == "cuda" or os.environ.get("PACKED_TEST_BF16") else torch.float32
        dense.to(device, dtype)
        packed.to(device, dtype)
        x, txt = x.to(device, dtype), txt.to(device, dtype)
        t, mask = t.to(device), mask.to(device)
        ref = torch.randn_like(x)
        args = (x, t, txt, mask)
        output = packed(*args, reference_latents=[ref])
        for i in range(3):
            sample = packed(*(v[i:i+1] for v in args), reference_latents=[ref[i:i+1]])
            if dtype == torch.bfloat16:
                torch.testing.assert_close(output[i:i+1], sample, rtol=0.035, atol=0.016)
            else:
                torch.testing.assert_close(output[i:i+1], sample, rtol=2e-5, atol=8e-6)
        txt[~mask] = 1e4
        torch.testing.assert_close(packed(*args, reference_latents=[ref]), output)
        a = dense(*args, reference_latents=[ref], feature_layers=[0, 2])
        b = packed(*args, reference_latents=[ref], feature_layers=[0, 2])
        torch.testing.assert_close(a, b, rtol=0, atol=0)
