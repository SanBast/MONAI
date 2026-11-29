# Copyright (c) MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import subprocess
import sys
import unittest

from monai.apps import nnqc


class TestNNQCPackage(unittest.TestCase):
    def test_presets_are_found(self):
        self.assertEqual(nnqc.available_tasks(), ["cardiac", "liver", "prostate", "spleen"])

    def test_spleen_preset_resolves(self):
        cfg = nnqc.resolve_config(task="spleen", stage="diffusion")
        self.assertEqual(cfg.task, "Task09_Spleen")

    def test_import_monai_skips_heavy_nnqc_modules(self):
        # these need optional packages (UniMedCLIP's open_clip fork, cv2, tensorboard), so `import monai` must skip them
        heavy = ["conditioning", "infer", "train", "evaluate"]
        code = f"import sys, monai; print([m for m in {heavy} if 'monai.apps.nnqc.' + m in sys.modules])"
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
        self.assertEqual(out.stdout.strip(), "[]")


if __name__ == "__main__":
    unittest.main()
