import json
import os
import unittest
import uuid
from pathlib import Path

import numpy as np
import torch

from ashreader.inference import InferenceGeometry, blend_window, infer_rows, predict_segment, window_starts
from ashreader.volume import NpyVolume, ZarrV2Volume


class PixelModel(torch.nn.Module):
    def forward(self, x):
        return x[:, 0] / 100 - 1 + x[:, 1].mean((1, 2))[:, None, None] / 255


class SegmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        base = Path(os.environ.get("ASHREADER_TEST_OUTPUT", "ashreader-test-artifacts"))
        base.mkdir(parents=True, exist_ok=True)
        cls.root = base / uuid.uuid4().hex
        cls.root.mkdir(exist_ok=False)
        grid = np.indices((65, 139, 173), dtype=np.int16)
        cls.data = (grid[0] * 5 + grid[1] * 2 + grid[2] * 3).astype(np.uint8)
        cls.npy = cls.root / "surface.npy"
        with cls.npy.open("xb") as handle:
            np.save(handle, cls.data, allow_pickle=False)

    def _zarr_fixture(self, name, order="C", separator=".", compressed=False, omit=None):
        directory = self.root / name
        directory.mkdir(exist_ok=False)
        chunk_shape = (16, 51, 47)
        codec = None
        if compressed:
            try:
                from numcodecs import Blosc
            except ImportError:
                self.skipTest("optional numcodecs unavailable")
            codec = Blosc(cname="zstd", clevel=1, shuffle=Blosc.SHUFFLE)
        metadata = {"zarr_format": 2, "shape": list(self.data.shape), "chunks": list(chunk_shape),
                    "dtype": "|u1", "fill_value": 19, "order": order, "filters": None,
                    "dimension_separator": separator, "compressor": codec.get_config() if codec else None}
        with (directory / ".zarray").open("x", encoding="utf-8") as handle:
            json.dump(metadata, handle)
        expected = self.data.copy()
        for iz, z in enumerate(range(0, 65, chunk_shape[0])):
            for iy, y in enumerate(range(0, self.data.shape[1], chunk_shape[1])):
                for ix, x in enumerate(range(0, self.data.shape[2], chunk_shape[2])):
                    source = self.data[z:z + chunk_shape[0], y:y + chunk_shape[1], x:x + chunk_shape[2]]
                    if (iz, iy, ix) == omit:
                        expected[z:z + chunk_shape[0], y:y + chunk_shape[1], x:x + chunk_shape[2]] = 19
                        continue
                    chunk = np.full(chunk_shape, 19, dtype=np.uint8)
                    chunk[:source.shape[0], :source.shape[1], :source.shape[2]] = source
                    raw = chunk.tobytes(order=order)
                    path = directory / separator.join(map(str, (iz, iy, ix)))
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with path.open("xb") as handle:
                        handle.write(codec.encode(raw) if codec else raw)
        return directory, expected, np.prod(chunk_shape)

    def test_zarr_raw_and_missing_chunks(self):
        directory, expected, size = self._zarr_fixture("raw_zarr", order="F", separator="/", omit=(1, 1, 1))
        volume = ZarrV2Volume(directory, cache_bytes=int(size) * 2)
        bounds = ((4, 55), (20, 123), (23, 149))
        self.assertTrue(np.array_equal(volume.read(bounds), expected[4:55, 20:123, 23:149]))
        self.assertLessEqual(volume.cache_bytes, int(size) * 2)
        with self.assertRaises(ValueError):
            ZarrV2Volume(directory, max_chunk_bytes=int(size) - 1)

    def test_zarr_compression_and_cache(self):
        directory, expected, size = self._zarr_fixture("compressed_zarr", compressed=True)
        volume = ZarrV2Volume(directory, cache_bytes=int(size))
        bounds = ((5, 10), (6, 14), (3, 10))
        self.assertTrue(np.array_equal(volume.read(bounds), expected[5:10, 6:14, 3:10]))
        volume.read(bounds)
        self.assertEqual(volume.chunks_read, 1)
        self.assertEqual(volume.cache_hits, 1)
        self.assertLessEqual(volume.cache_bytes, int(size))

    def _dense_reference(self, roi, stride):
        y0, y1, x0, x1 = roi
        height, width = y1 - y0, x1 - x0
        total = np.zeros((height, width), dtype=np.float32)
        weights = np.zeros_like(total)
        blend = blend_window(stride)
        model = PixelModel().eval()
        for y in window_starts(height, stride):
            for x in window_starts(width, stride):
                h, w = min(128, height - y), min(128, width - x)
                source = self.data[8:56, y0 + y:y0 + y + h, x0 + x:x0 + x + w]
                padded = np.pad(source, ((0, 0), (0, 128 - h), (0, 128 - w)), mode="edge")
                with torch.no_grad():
                    probs = model(torch.from_numpy(padded[None]).float()).sigmoid().numpy()[0]
                total[y:y + h, x:x + w] += probs[:h, :w] * blend[:h, :w]
                weights[y:y + h, x:x + w] += blend[:h, :w]
        return total / weights

    def test_streamed_blending_and_roi(self):
        volume = NpyVolume(self.npy)
        for roi, stride in [((0, 139, 0, 173), 64), ((0, 139, 0, 173), 128), ((8, 91, 4, 169), 47)]:
            rows = []
            infer_rows(volume, PixelModel(), rows.append, roi=roi, stride=stride, batch_size=3)
            streamed = np.concatenate(rows)
            self.assertTrue(np.allclose(streamed, self._dense_reference(roi, stride), rtol=0, atol=1e-6))
        with self.assertRaises(ValueError):
            infer_rows(volume, PixelModel(), lambda _: self.fail("Memory limit was not enforced"), max_buffer_bytes=1)

    def test_npy_and_tiff_outputs(self):
        volume = NpyVolume(self.npy)
        roi = (0, 139, 9, 168)
        output = self.root / "pred.npy"
        result = predict_segment(volume, PixelModel(), output, roi=roi, stride=64)
        stored = np.load(output, allow_pickle=False)
        self.assertTrue(np.allclose(stored, self._dense_reference(roi, 64), rtol=0, atol=1e-6))
        self.assertEqual(result["status"], "complete")
        self.assertTrue(output.with_name(output.name + ".receipt.json").is_file())
        with self.assertRaises(FileExistsError):
            predict_segment(volume, PixelModel(), output, roi=roi)
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("optional Pillow unavailable for TIFF verification")
        tiff = self.root / "pred.tif"
        predict_segment(volume, PixelModel(), tiff, roi=roi, stride=64)
        with Image.open(tiff) as image:
            self.assertEqual(image.mode, "L")
            self.assertTrue(np.array_equal(np.asarray(image), np.rint(stored * 255).astype(np.uint8)))
            self.assertEqual(image.tag_v2[278], 128)
            self.assertEqual(len(image.tag_v2[273]), 2)

    def test_interruption_preserves_partial_without_receipt(self):
        output = self.root / "interrupted.npy"
        calls = 0

        def poll():
            nonlocal calls
            calls += 1
            if calls == 2:
                raise InterruptedError("test")

        with self.assertRaises(InterruptedError):
            predict_segment(NpyVolume(self.npy), PixelModel(), output, batch_size=1, poll=poll)
        self.assertTrue(output.is_file())
        self.assertFalse(output.with_name(output.name + ".receipt.json").exists())
        with self.assertRaises(FileExistsError):
            predict_segment(NpyVolume(self.npy), PixelModel(), output)

    def test_explicit_5d_model_adapter(self):
        class VolumeModel(torch.nn.Module):
            def forward(self, x):
                if x.ndim != 5 or x.shape[1:] != (1, 64, 256, 256):
                    raise ValueError("Invalid model input")
                return x[:, :, 5] / 255

        depth = np.broadcast_to(np.arange(64, dtype=np.uint8)[:, None, None], (64, 137, 289)).copy()
        depth[5] = np.arange(289, dtype=np.int16)[None, :].astype(np.uint8)
        path = self.root / "adapter_volume.npy"
        with path.open("xb") as handle:
            np.save(handle, depth, allow_pickle=False)
        volume = NpyVolume(path)
        with self.assertRaises(ValueError):
            predict_segment(volume, PixelModel(), self.root / "wrong_depth.npy")
        self.assertFalse((self.root / "wrong_depth.npy").exists())
        geometry = InferenceGeometry(volume_depth=64, depth_start=0, depth_stop=64,
                                     patch_size=256, input_3d=True, output_logits=False)
        output = self.root / "adapter_pred.npy"
        predict_segment(volume, VolumeModel(), output, stride=128, batch_size=2, layout="contiguous", geometry=geometry)
        self.assertTrue(np.allclose(np.load(output, allow_pickle=False), depth[5].astype(np.float32)/255, rtol=0, atol=1e-6))


if __name__ == "__main__":
    unittest.main()
