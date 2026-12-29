from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from scripts.rehearse_demo import read_photo


class RehearsalPhotoTests(unittest.TestCase):
    def test_upload_becomes_a_bgr_array(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'sample.png'
            Image.new('RGB', (3, 2), (240, 100, 10)).save(path)
            pixels = read_photo(path)
        self.assertIsInstance(pixels, np.ndarray)
        self.assertEqual(pixels.shape, (2, 3, 3))
        self.assertEqual(pixels.dtype, np.uint8)
        self.assertEqual(pixels[0, 0].tolist(), [10, 100, 240])

    def test_invalid_upload_is_rejected(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'invalid.jpg'
            path.write_bytes(b'invalid')
            with self.assertRaises(ValueError):
                read_photo(path)
