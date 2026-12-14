import io
import unittest

import torch
from models.giga_transformer import GigaExpTransformer


class ReferenceConditionTest(unittest.TestCase):
    def test_order_gradients_checkpoint_and_budget(self):
        torch.manual_seed(871)
        args = dict(in_channels=4, out_channels=4, dim=64, text_dim=16, heads=2,
                    layers=2, ffn_dim=96, rope_axes_dims=(8, 8, 8, 8),
                    adaln_type="basis", adaln_rank=8, final_image_only=True)
        baseline = GigaExpTransformer(**args).eval()
        model = GigaExpTransformer(**args, reference_conditioning=True, max_conditioned_tokens=40).eval()
        self.assertEqual(model.load_state_dict(baseline.state_dict(), strict=False).missing_keys, ["e_ref"])
        self.assertEqual(model.e_ref.count_nonzero().item(), 0)
        x = torch.randn(2,4,1,2,3)
        text = torch.randn(2,3,16)
        mask = torch.tensor([[1,1,1],[1,1,0]], dtype=torch.bool)
        inputs = (x, torch.tensor([301., 727.]), text, mask)
        torch.testing.assert_close(model(*inputs), baseline(*inputs), atol=0, rtol=0)
        a, b = (torch.randn_like(x, requires_grad=True) for _ in range(2))
        pred = model(*inputs, reference_latents=[a,b])
        swapped = model(*inputs, reference_latents=[b,a])
        self.assertEqual(pred.shape, x.shape)
        self.assertGreater((pred-swapped).abs().max().item(), 1e-7)
        grads = torch.autograd.grad(pred.square().mean(), (a,b,model.e_ref))
        self.assertTrue(all(torch.isfinite(g).all() and g.abs().sum()>0 for g in grads))
        snapshot = io.BytesIO()
        torch.save(model.state_dict(), snapshot)
        snapshot.seek(0)
        copy = GigaExpTransformer(**args, reference_conditioning=True).eval()
        copy.load_state_dict(torch.load(snapshot, weights_only=True), strict=True)
        torch.testing.assert_close(copy(*inputs, reference_latents=[a,b]), pred, atol=0, rtol=0)
        with self.assertRaisesRegex(ValueError, "max_conditioned_tokens"):
            model(*inputs, reference_latents=[a]*6)
        for h, w in [(1, 4), (3, 1)]:
            with self.assertRaisesRegex(ValueError, "Reference spatial size"):
                model(*inputs, reference_latents=[a, a.new_zeros(2, 4, 1, h, w)])


class EditContractTest(unittest.TestCase):
    def test_reference_fits_both_output_axes(self):
        from PIL import Image
        from data.datasets.reference_edit import image_pixels
        for original, output, expected in [
            ((1024, 512), (256, 512), (256, 128)),
            ((512, 1024), (512, 256), (128, 256)),
            ((512, 512), (384, 256), (256, 256)),
            ((128, 64), (512, 256), (128, 64)),
        ]:
            with self.subTest(original=original, output=output):
                pixels = image_pixels(Image.new("RGB", original), 512, 16, target_size=output)
                self.assertEqual(pixels.shape[-2:], expected[::-1])

    def test_fixed_validation_rows_excluded_across_chunk_boundaries(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from data.datasets.reference_edit import EditRows
        with TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "test.json"
            name = "A/parquet/part.parquet"
            manifest.write_text(json.dumps([[name, 130]]))
            heldout = [dict(source="A", shard="part.parquet", row=i) for i in (0, 63, 64, 129)]
            cfg = dict(edit_database_path=tmp, long_edge=512)
            dataset = EditRows(cfg, manifest, 42, heldout=heldout)
            available = sorted(i for _, start, count in dataset.chunks for i in range(start, start + count))
            self.assertEqual(available, [i for i in range(130) if i not in (0, 63, 64, 129)])
            self.assertNotEqual(dataset.signature, EditRows(cfg, manifest, 42).signature)

    def test_target_role_and_input_order(self):
        from data.datasets.reference_edit import split_edit
        members = [{"id": "x__img_after.png"}, {"id": "x__img_before2.png"}, {"id": "x__img_before1.png"}]
        prompt, refs, target = split_edit({"edit_prompt": "use the first reference", "images": members})
        self.assertEqual(refs, members[1:])
        self.assertEqual(target, members[0])
        with self.assertRaises(ValueError):
            split_edit({"edit_prompt": prompt, "images": members[1:]})

    def test_sample_fraction_and_cursor(self):
        from types import SimpleNamespace
        from data.datasets.reference_edit import ReferenceMix
        rows = SimpleNamespace(signature=("manifest", 42, 512, 16))
        config = {"task_sample_weights": {"t2i": .70, "ref2i": .30}}
        mix = ReferenceMix(config, rows, None, 0)
        total = 0
        for i in range(1000):
            if mix.wants_edit(total, mix.seen):
                mix.seen += 1
                total += 1
            else:
                total += 8
            if i == 499:
                mix = ReferenceMix(config, rows, mix.state_dict(), 250)
        self.assertAlmostEqual(mix.seen / total, .30, delta=.002)
        with self.assertRaises(ValueError):
            ReferenceMix(config, rows, None, 1)


if __name__ == "__main__":
    unittest.main()
